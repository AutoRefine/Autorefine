"""Structured trajectory analysis with an injected text model."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from autorefine.artifacts.models import Artifact, ArtifactKind, artifact_kind

from ._response import parse_json_object
from .clustering import (
    ClusterProposal,
    CompatibilityJudgment,
    ProposedCluster,
    RecordDescriptor,
    review_clusters,
)
from .models import (
    AnalysisDeferral,
    AnalysisReport,
    InterventionSpecification,
    NegativeBoundary,
    StateRequirement,
    TrajectoryRecord,
)
from .policy import DEFAULT_COMPILATION_POLICY, CompilationPolicy

TextModel = Callable[[str, str], str]


class TrajectoryAnalyzer(Protocol):
    def analyze_report(
        self,
        records: Sequence[TrajectoryRecord],
        active_artifacts: Sequence[Artifact] = (),
    ) -> AnalysisReport:
        """Extract evidence-grounded specifications and explicit deferrals.

        The active artifacts are what makes a revision expressible: an analyzer
        that cannot see the repository has no identifier to name in ``revises``,
        so every batch would propose new artifacts and the revision path would
        never be reached.
        """


_OPTIONAL_ARTIFACT_TYPE = """\
- artifact_type, optionally one of "rule", "skill", or "subagent"; it is only
  consulted under direct type selection"""

_REQUIRED_ARTIFACT_TYPE = """\
- artifact_type, required, exactly one of "rule", "skill", or "subagent"; name
  the runtime that must own this behavior, because no other type is attempted"""


class StructuredTrajectoryAnalyzer:
    """Convert trajectory batches into validated intervention specifications.

    The analyzer takes the same :class:`CompilationPolicy` as the compiler:
    under direct type selection the declared artifact type is the only type ever
    attempted, so the prompt has to demand it instead of offering it.
    """

    SYSTEM_PROMPT_TEMPLATE = """\
Analyze the supplied successful and failed agent trajectories.
Separate observed facts from proposed corrections, and cite the supplied
"record_id:span_id" references for every field you emit.

Return one JSON object with these keys.

"descriptors": one entry per record you use, containing
- record_id
- activation: the observable condition under which the record's behavior applies
- objective: the corrective behavioral scope
- state_requirements: each with name and lifetime
- dependent_decisions
- completion_condition
- evidence_refs: spans from this record only

"compatibility": one entry per pair of records you place in the same cluster,
containing left_record_id, right_record_id, evidence_refs, and the four boolean
judgments activation_equivalent, objective_equivalent, state_compatible, and
decision_completion_compatible.

"clusters": one entry per proposed intervention, containing cluster_id,
record_ids, and a "specification" object with
- specification_id
- activation, objective, and completion_condition copied verbatim from one
  member descriptor
- required_observations
- state_requirements, each with name and lifetime
- dependent_decisions
- state_requirements and dependent_decisions must be the union of what the member
  descriptors declare: adding to them and dropping from them are both rejected
- correction_evidence: spans from failed member records
- preservation_evidence: spans from successful member records, and from the
  records listed as this cluster's negative boundaries
- field_evidence, mapping activation, objective, required_observations,
  state_requirements, dependent_decisions, and completion_condition to evidence
  references from member records only
- revises, optional: the artifact_id from "active_artifacts" whose behavior this
  intervention corrects. Name one only when the cluster's evidence contradicts
  that artifact; a new artifact for an unclaimed behavior must leave this out.
{artifact_type_field}

"negative_boundaries": records outside a cluster whose already-correct behavior
the cluster must not change, each with cluster_id, record_id, reason, and
evidence_refs. Emit a descriptor for each of them as well, because an unchecked
boundary omits the cluster. Their activation must differ from the cluster
activation, which is copied verbatim from a member descriptor; if it does not
differ, omit the cluster rather than rewording either one.

"deferral_reason": the records you deliberately gave up on, and why.
"""

    def __init__(
        self,
        text_model: TextModel,
        policy: CompilationPolicy = DEFAULT_COMPILATION_POLICY,
    ) -> None:
        self._text_model = text_model
        self._system_prompt = self.SYSTEM_PROMPT_TEMPLATE.format(
            artifact_type_field=(
                _REQUIRED_ARTIFACT_TYPE
                if policy.requires_declared_type
                else _OPTIONAL_ARTIFACT_TYPE
            )
        )

    def analyze_report(
        self,
        records: Sequence[TrajectoryRecord],
        active_artifacts: Sequence[Artifact] = (),
    ) -> AnalysisReport:
        record_tuple = tuple(records)
        if not record_tuple:
            return AnalysisReport(
                deferrals=(
                    AnalysisDeferral("No trajectory records were supplied"),
                )
            )
        response = self._text_model(
            self._system_prompt,
            _serialize_records(record_tuple, active_artifacts),
        )
        proposal = parse_cluster_proposal(parse_json_object(response, "Analyzer"))
        return review_clusters(
            proposal,
            record_tuple,
            tuple(artifact.artifact_id for artifact in active_artifacts),
        )


def parse_cluster_proposal(value: Mapping[str, Any]) -> ClusterProposal:
    """Parse an analyzer response without interpreting any of its judgments.

    A malformed entry defers only the records it names, matching the paper's rule
    that an unparseable output or a missing required field defers the record. The
    response-level contradictions that cannot be attributed to any record -- a
    non-object body, a key that is not a list, a repeated identifier -- still
    raise and discard the batch. Nothing is guessed or filled in either way.
    """

    deferrals: list[AnalysisDeferral] = []
    return ClusterProposal(
        descriptors=_parse_entries(
            _object_list(value.get("descriptors"), "descriptors"),
            _parse_descriptor,
            "descriptor",
            deferrals,
        ),
        clusters=_parse_entries(
            _object_list(value.get("clusters"), "clusters"),
            _parse_cluster,
            "cluster",
            deferrals,
        ),
        compatibility=_parse_entries(
            _object_list(value.get("compatibility"), "compatibility"),
            _parse_compatibility,
            "compatibility judgment",
            deferrals,
        ),
        negative_boundaries=_parse_entries(
            _object_list(
                value.get("negative_boundaries"),
                "negative_boundaries",
            ),
            _parse_negative_boundary,
            "negative boundary",
            deferrals,
        ),
        deferral_reason=_optional_text(value.get("deferral_reason"), "deferral_reason"),
        parse_deferrals=tuple(deferrals),
    )


def _parse_entries(
    items: Sequence[Mapping[str, Any]],
    parse: Callable[[Mapping[str, Any]], Any],
    label: str,
    deferrals: list[AnalysisDeferral],
) -> tuple[Any, ...]:
    parsed: list[Any] = []
    for item in items:
        try:
            parsed.append(parse(item))
        except (KeyError, TypeError, ValueError) as error:
            deferrals.append(
                AnalysisDeferral(
                    reason=f"{label} entry was unusable: {error}",
                    proposed_cluster_id=_attributed_cluster_id(item),
                    record_ids=_attributed_records(item),
                )
            )
    return tuple(parsed)


def _attributed_cluster_id(item: Mapping[str, Any]) -> str | None:
    value = item.get("cluster_id")
    return value.strip() or None if isinstance(value, str) else None


def _attributed_records(item: Mapping[str, Any]) -> tuple[str, ...]:
    """Recover whatever record IDs a rejected entry still names."""

    named: list[str] = []
    for field_name in ("record_id", "left_record_id", "right_record_id"):
        value = item.get(field_name)
        if isinstance(value, str) and value.strip():
            named.append(value.strip())
    declared = item.get("record_ids")
    if isinstance(declared, list):
        named.extend(
            value.strip()
            for value in declared
            if isinstance(value, str) and value.strip()
        )
    return tuple(dict.fromkeys(named))


def _serialize_records(
    records: Sequence[TrajectoryRecord],
    active_artifacts: Sequence[Artifact] = (),
) -> str:
    value = {
        "active_artifacts": [
            {
                "artifact_id": artifact.artifact_id,
                "artifact_type": artifact_kind(artifact).value,
                "name": artifact.name,
                "version": artifact.version,
                "description": artifact.description,
                "activation": dict(artifact.activation),
            }
            for artifact in active_artifacts
        ],
        "records": [
            {
                "record_id": record.record_id,
                "outcome": record.outcome.value,
                "task": record.task,
                "metadata": dict(record.metadata),
                "spans": [
                    {
                        "span_id": span.span_id,
                        "position": span.position,
                        "content": span.content,
                        "metadata": dict(span.metadata),
                    }
                    for span in record.spans
                ],
            }
            for record in records
        ]
    }
    return json.dumps(value, ensure_ascii=False, indent=2)


def _object_list(value: object, field_name: str) -> tuple[Mapping[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise TypeError(f"{field_name} must be a list")
    if any(not isinstance(item, dict) for item in value):
        raise TypeError(f"{field_name} entries must be objects")
    return tuple(value)


def _parse_descriptor(value: Mapping[str, Any]) -> RecordDescriptor:
    _require_fields(
        value,
        (
            "record_id",
            "activation",
            "objective",
            "state_requirements",
            "dependent_decisions",
            "completion_condition",
            "evidence_refs",
        ),
        "Descriptor",
    )
    return RecordDescriptor(
        record_id=_text(value["record_id"], "record_id"),
        activation=_object(value["activation"], "descriptor activation"),
        objective=_text(value["objective"], "objective"),
        state_requirements=_parse_state_requirements(value["state_requirements"]),
        dependent_decisions=_string_tuple(
            value["dependent_decisions"],
            "dependent_decisions",
        ),
        completion_condition=_text(value["completion_condition"], "completion_condition"),
        evidence_refs=_string_tuple(value["evidence_refs"], "evidence_refs"),
    )


def _parse_compatibility(value: Mapping[str, Any]) -> CompatibilityJudgment:
    _require_fields(
        value,
        (
            "left_record_id",
            "right_record_id",
            "activation_equivalent",
            "objective_equivalent",
            "state_compatible",
            "decision_completion_compatible",
            "evidence_refs",
        ),
        "Compatibility judgment",
    )
    return CompatibilityJudgment(
        left_record_id=_text(value["left_record_id"], "left_record_id"),
        right_record_id=_text(value["right_record_id"], "right_record_id"),
        activation_equivalent=_boolean(value["activation_equivalent"]),
        objective_equivalent=_boolean(value["objective_equivalent"]),
        state_compatible=_boolean(value["state_compatible"]),
        decision_completion_compatible=_boolean(
            value["decision_completion_compatible"]
        ),
        evidence_refs=_string_tuple(value["evidence_refs"], "evidence_refs"),
    )


def _parse_negative_boundary(value: Mapping[str, Any]) -> NegativeBoundary:
    _require_fields(
        value,
        ("cluster_id", "record_id", "reason"),
        "Negative boundary",
    )
    return NegativeBoundary(
        cluster_id=_text(value["cluster_id"], "cluster_id"),
        record_id=_text(value["record_id"], "record_id"),
        reason=_text(value["reason"], "reason"),
        evidence_refs=_string_tuple(
            value.get("evidence_refs", []),
            "evidence_refs",
        ),
    )


def _parse_cluster(value: Mapping[str, Any]) -> ProposedCluster:
    _require_fields(
        value,
        ("cluster_id", "record_ids", "specification"),
        "Cluster",
    )
    return ProposedCluster(
        cluster_id=_text(value["cluster_id"], "cluster_id"),
        record_ids=_string_tuple(value["record_ids"], "record_ids"),
        specification=_parse_specification(
            _object(value["specification"], "cluster specification")
        ),
    )


def _parse_specification(value: Mapping[str, Any]) -> InterventionSpecification:
    _require_fields(
        value,
        (
            "specification_id",
            "activation",
            "objective",
            "required_observations",
            "state_requirements",
            "dependent_decisions",
            "completion_condition",
            "correction_evidence",
            "preservation_evidence",
        ),
        "Specification",
    )
    return InterventionSpecification(
        specification_id=_text(value["specification_id"], "specification_id"),
        activation=_object(value["activation"], "specification activation"),
        objective=_text(value["objective"], "objective"),
        required_observations=_string_tuple(
            value["required_observations"],
            "required_observations",
        ),
        state_requirements=_parse_state_requirements(value["state_requirements"]),
        dependent_decisions=_string_tuple(
            value["dependent_decisions"],
            "dependent_decisions",
        ),
        completion_condition=_text(value["completion_condition"], "completion_condition"),
        correction_evidence=_string_tuple(
            value["correction_evidence"],
            "correction_evidence",
        ),
        preservation_evidence=_string_tuple(
            value["preservation_evidence"],
            "preservation_evidence",
        ),
        field_evidence=_parse_field_evidence(value.get("field_evidence", {})),
        metadata=_object(value.get("metadata", {}), "specification metadata"),
        declared_artifact_type=_parse_artifact_type(value.get("artifact_type")),
        revises=_optional_text(value.get("revises"), "revises"),
    )


def _parse_artifact_type(value: object) -> ArtifactKind | None:
    if value is None or not str(value).strip():
        return None
    try:
        return ArtifactKind(str(value).strip().lower())
    except ValueError as error:
        raise ValueError(f"Unknown declared artifact type: {value!r}") from error


def _parse_field_evidence(value: object) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, dict):
        raise TypeError("field_evidence must be an object")
    return {
        str(field_name): _string_tuple(references, "field_evidence")
        for field_name, references in value.items()
    }


def _parse_state_requirements(value: object) -> tuple[StateRequirement, ...]:
    if not isinstance(value, list):
        raise TypeError("state_requirements must be a list")
    return tuple(_parse_state_requirement(item) for item in value)


def _parse_state_requirement(value: object) -> StateRequirement:
    if not isinstance(value, dict):
        raise TypeError("State requirements must be objects")
    return StateRequirement(
        name=_text(value["name"], "name"),
        lifetime=_text(value["lifetime"], "lifetime"),
    )


def _require_fields(
    value: Mapping[str, Any],
    required: Sequence[str],
    label: str,
) -> None:
    missing = sorted(set(required) - set(value))
    if missing:
        raise ValueError(f"{label} is missing fields: " + ", ".join(missing))


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return dict(value)


def _boolean(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("Compatibility judgments must be booleans")
    return value


def _text(value: object, field_name: str) -> str:
    """Reject a non-string where a string is required.

    Coercing with ``str`` would turn a JSON ``null`` into the literal reference
    ``"None"`` and a nested object into a Python repr, so a type error would
    resurface later disguised as an unresolved citation.
    """

    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    return value.strip()


def _optional_text(value: object, field_name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    return value.strip()


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{field_name} must be a list")
    return tuple(
        text
        for text in (_text(item, f"{field_name} entries") for item in value)
        if text
    )
