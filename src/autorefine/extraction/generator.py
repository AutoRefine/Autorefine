"""Type-specific artifact proposal generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from autorefine.artifacts.models import (
    ArtifactKind,
    RuleArtifact,
    SkillArtifact,
    SubagentArtifact,
)

from ._response import parse_json_object
from .analyzer import TextModel
from .models import (
    BoundaryCoverage,
    BoundaryProposal,
    ClosureDimension,
    InterventionSpecification,
)


class CandidateGenerator(Protocol):
    def generate(
        self,
        specification: InterventionSpecification,
        artifact_type: ArtifactKind,
        prior_witnesses: Sequence[str],
    ) -> BoundaryProposal:
        """Generate one proposal for the requested execution boundary."""


class StructuredCandidateGenerator:
    """Generate typed proposals without depending on a model provider."""

    SYSTEM_PROMPT = """\
Generate one reusable agent artifact proposal for the requested artifact type.
Use only the supplied intervention specification and evidence references.
Return one JSON object without markdown.

Common fields:
- name, description
- contract: fields required by the requested type
- coverage: observations, state_variables, decisions, completion, evidence

Coverage evidence is an object with observation, state, decision, and
completion arrays. Each value must be a supplied evidence reference.
State coverage uses the exact `name@lifetime` values declared by
state_requirements. A Rule cannot close a specification with declared state;
a Skill must declare every required state value in inputs.

Rule contract fields:
- trigger, response, verification

A trigger is a falsifiable predicate over required_observations:
{"all": [...]} or {"any": [...]} of {"field", "op", "value"} entries, optionally
{"not": {...}}. Allowed ops are eq, ne, gt, gte, lt, lte, in, contains. Every
field must be a declared required observation, and `always` is not a trigger.

Skill contract fields:
- inputs, steps, completion_contract, recovery
- required_tools, required_tool_groups

Subagent contract fields:
- system_prompt, input_schema, output_schema, allowed_tools
- success_condition, failure_condition, summary_contract
- isolated_context, max_calls_per_run

Subagents must use isolated_context=true, an input_schema that declares
"additionalProperties": false, and a small bounded max_calls_per_run. The
output_schema must list its return fields in "required", and one required
field must be a status that separates successful termination from failed
termination, either an "enum" with at least two members or a boolean.
"""

    def __init__(self, text_model: TextModel) -> None:
        self._text_model = text_model

    def generate(
        self,
        specification: InterventionSpecification,
        artifact_type: ArtifactKind,
        prior_witnesses: Sequence[str],
    ) -> BoundaryProposal:
        request = {
            "artifact_type": artifact_type.value,
            "specification": _specification_dict(specification),
            "prior_witnesses": list(prior_witnesses),
        }
        response = self._text_model(
            self.SYSTEM_PROMPT,
            json.dumps(request, ensure_ascii=False, indent=2),
        )
        value = parse_json_object(response, "Candidate")
        return _parse_proposal(value, artifact_type, specification)


def _specification_dict(
    specification: InterventionSpecification,
) -> dict[str, Any]:
    return {
        "specification_id": specification.specification_id,
        "activation": dict(specification.activation),
        "objective": specification.objective,
        "required_observations": list(specification.required_observations),
        "state_requirements": [
            {"name": item.name, "lifetime": item.lifetime}
            for item in specification.state_requirements
        ],
        "dependent_decisions": list(specification.dependent_decisions),
        "completion_condition": specification.completion_condition,
        "correction_evidence": list(specification.correction_evidence),
        "preservation_evidence": list(specification.preservation_evidence),
        "field_evidence": {
            field_name: list(references)
            for field_name, references in specification.field_evidence.items()
        },
    }


def _parse_proposal(
    value: Mapping[str, Any],
    artifact_type: ArtifactKind,
    specification: InterventionSpecification,
) -> BoundaryProposal:
    name = _required_text(value, "name")
    description = _required_text(value, "description")
    contract = _required_mapping(value, "contract")
    coverage = _parse_coverage(_required_mapping(value, "coverage"))
    artifact_id = _artifact_id(specification, artifact_type, name)
    if artifact_type is ArtifactKind.RULE:
        artifact = RuleArtifact(
            artifact_id=artifact_id,
            name=_runtime_name(name),
            description=description,
            trigger=_required_mapping(contract, "trigger"),
            response=_required_text(contract, "response"),
            verification=_required_text(contract, "verification"),
            activation=specification.activation,
        )
    elif artifact_type is ArtifactKind.SKILL:
        artifact = SkillArtifact(
            artifact_id=artifact_id,
            name=_runtime_name(name),
            description=description,
            inputs=_string_tuple(contract, "inputs"),
            steps=_string_tuple(contract, "steps"),
            completion_contract=_required_text(
                contract,
                "completion_contract",
            ),
            recovery=_required_text(contract, "recovery"),
            required_tools=_string_tuple(
                contract,
                "required_tools",
                required=False,
            ),
            required_tool_groups=_string_groups(
                contract,
                "required_tool_groups",
            ),
            activation=specification.activation,
        )
    else:
        artifact = SubagentArtifact(
            artifact_id=artifact_id,
            name=_runtime_name(name),
            description=description,
            system_prompt=_required_text(contract, "system_prompt"),
            input_schema=_required_mapping(contract, "input_schema"),
            output_schema=_required_mapping(contract, "output_schema"),
            allowed_tools=_string_tuple(
                contract,
                "allowed_tools",
                required=False,
            ),
            success_condition=_required_text(
                contract,
                "success_condition",
            ),
            failure_condition=_required_text(
                contract,
                "failure_condition",
            ),
            summary_contract=_required_text(
                contract,
                "summary_contract",
            ),
            isolated_context=_boolean(
                contract,
                "isolated_context",
                default=True,
            ),
            max_calls_per_run=_positive_integer(
                contract,
                "max_calls_per_run",
                default=1,
            ),
            activation=specification.activation,
        )
    return BoundaryProposal(
        artifact_type=artifact_type,
        artifact=artifact,
        coverage=coverage,
    )


_COVERAGE_KEYS = frozenset(
    {
        "observations",
        "state_variables",
        "decisions",
        "completion",
        "evidence",
    }
)
_EVIDENCE_KEYS = frozenset(dimension.value for dimension in ClosureDimension)


def _parse_coverage(value: Mapping[str, Any]) -> BoundaryCoverage:
    """Parse the shape of a coverage claim without judging its sufficiency.

    A dimension the specification never required is legitimately uncovered: a
    Rule owns no state at all, so demanding a non-empty ``state_variables`` here
    would make the narrowest artifact type impossible to propose. Whether the
    claim covers what was asked is decided against the specification, by
    ``evaluate_closure``. Unknown keys are still refused, because an empty
    dimension and a misspelled one would otherwise be indistinguishable.
    """

    evidence_value = _required_mapping(value, "evidence")
    _reject_unknown_keys(value, _COVERAGE_KEYS, "coverage")
    _reject_unknown_keys(evidence_value, _EVIDENCE_KEYS, "coverage evidence")
    evidence = {
        dimension: _string_tuple(
            evidence_value,
            dimension.value,
            required=False,
        )
        for dimension in ClosureDimension
    }
    return BoundaryCoverage(
        observations=_string_tuple(value, "observations", required=False),
        state_variables=_string_tuple(value, "state_variables", required=False),
        decisions=_string_tuple(value, "decisions", required=False),
        completion=_boolean(value, "completion", default=False),
        evidence=evidence,
    )


def _reject_unknown_keys(
    value: Mapping[str, Any],
    known: frozenset[str],
    owner: str,
) -> None:
    unknown = sorted(set(value) - known)
    if unknown:
        raise ValueError(f"Unknown {owner} fields: " + ", ".join(unknown))


def _required_mapping(
    value: Mapping[str, Any],
    field_name: str,
) -> dict[str, Any]:
    field_value = value.get(field_name)
    if not isinstance(field_value, dict):
        raise TypeError(f"{field_name} must be an object")
    return dict(field_value)


def _required_text(value: Mapping[str, Any], field_name: str) -> str:
    text = str(value.get(field_name, "")).strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    return text


def _boolean(
    value: Mapping[str, Any],
    field_name: str,
    *,
    default: bool,
) -> bool:
    field_value = value.get(field_name, default)
    if not isinstance(field_value, bool):
        raise TypeError(f"{field_name} must be a boolean")
    return field_value


def _positive_integer(
    value: Mapping[str, Any],
    field_name: str,
    *,
    default: int,
) -> int:
    field_value = value.get(field_name, default)
    if (
        not isinstance(field_value, int)
        or isinstance(field_value, bool)
        or field_value < 1
    ):
        raise ValueError(f"{field_name} must be a positive integer")
    return field_value


def _string_tuple(
    value: Mapping[str, Any],
    field_name: str,
    *,
    required: bool = True,
) -> tuple[str, ...]:
    field_value = value.get(field_name)
    if field_value is None and not required:
        return ()
    if not isinstance(field_value, list):
        raise TypeError(f"{field_name} must be a list")
    result = tuple(str(item).strip() for item in field_value if str(item).strip())
    if required and not result:
        raise ValueError(f"{field_name} must not be empty")
    return result


def _string_groups(
    value: Mapping[str, Any],
    field_name: str,
) -> tuple[tuple[str, ...], ...]:
    field_value = value.get(field_name, [])
    if not isinstance(field_value, list):
        raise TypeError(f"{field_name} must be a list")
    groups = []
    for group in field_value:
        if not isinstance(group, list):
            raise TypeError(f"{field_name} entries must be lists")
        normalized = tuple(
            normalized_item
            for item in group
            if (normalized_item := str(item).strip())
        )
        if normalized:
            groups.append(normalized)
    return tuple(groups)


def _artifact_id(
    specification: InterventionSpecification,
    artifact_type: ArtifactKind,
    name: str,
) -> str:
    """Reuse the revised artifact's ID so a revision keeps its runtime slot.

    A new artifact stays scoped to its specification, which is what makes two
    unrelated interventions that picked the same name collide loudly on the
    bundle's name uniqueness rule instead of one quietly replacing the other.

    The runtime name is hashed rather than the generated one, since that is the
    name the bundle enforces uniqueness on.
    """

    if specification.revises:
        return specification.revises
    source = (
        f"{specification.specification_id}:{artifact_type.value}:"
        f"{_runtime_name(name)}"
    ).encode()
    return hashlib.sha256(source).hexdigest()[:16]


def _runtime_name(value: str) -> str:
    words = re.findall(r"[a-z0-9]+", value.casefold())
    if not words:
        raise ValueError("Artifact name must contain letters or numbers")
    return "-".join(words)
