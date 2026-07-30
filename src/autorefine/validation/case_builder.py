"""Derive contract probes from an artifact's own declared boundary."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from autorefine.artifacts.models import (
    Artifact,
    ArtifactKind,
    RuleArtifact,
    SkillArtifact,
    SubagentArtifact,
    artifact_kind,
    freeze_json_value,
)
from autorefine.extraction.models import ArtifactCandidate

from .artifact_contract import (
    SENTINEL,
    build_negative_observation,
    build_positive_observation,
    build_schema_probe,
    sufficient_tools,
)
from .contract import ContractCase, ContractGate


class CaseConstructionError(ValueError):
    """An artifact whose declared boundary admits no executable probe.

    This is a rejection, not a crash: an artifact that cannot state a condition
    under which it fires and one under which it withholds has no testable
    boundary, which is exactly what the contract gate exists to refuse.
    """


class ContractCaseBuilder:
    """Build the full required probe set for one candidate artifact.

    Every payload is read off the artifact itself, so a probe can only pass by
    the artifact honoring what it declared. The builder never invents a trigger
    or a schema field to make a probe constructible.
    """

    def build_contract_cases(
        self,
        candidate: ArtifactCandidate,
    ) -> tuple[ContractCase, ...]:
        artifact = candidate.artifact
        artifact_type = artifact_kind(artifact)
        payloads = dict(_payloads(artifact, artifact_type))
        required = ContractGate.REQUIRED_CATEGORIES[artifact_type]
        if set(payloads) != set(required):
            raise CaseConstructionError(
                f"{artifact_type.value} probes must cover exactly "
                + ", ".join(sorted(required))
            )
        return tuple(
            ContractCase(
                case_id=f"contract:{artifact.artifact_id}:{category}",
                artifact_type=artifact_type,
                category=category,
                payload=freeze_json_value(payload),
                metadata={"artifact_name": artifact.name},
            )
            for category, payload in sorted(payloads.items())
        )


def _payloads(
    artifact: Artifact,
    artifact_type: ArtifactKind,
) -> Iterator[tuple[str, Any]]:
    if artifact_type is ArtifactKind.RULE:
        return _rule_payloads(artifact)
    if artifact_type is ArtifactKind.SKILL:
        return _skill_payloads(artifact)
    if artifact_type is ArtifactKind.SUBAGENT:
        return _subagent_payloads(artifact)
    raise CaseConstructionError(f"no contract probes for {artifact_type.value}")


def _rule_payloads(artifact: RuleArtifact) -> Iterator[tuple[str, Any]]:
    try:
        positive = build_positive_observation(artifact.trigger)
        negative = build_negative_observation(artifact.trigger, positive)
    except (KeyError, TypeError, ValueError) as error:
        raise CaseConstructionError(
            f"rule {artifact.name} has no testable trigger: {error}"
        ) from error
    yield "positive_trigger", {"observation": positive}
    yield "negative_trigger", {"observation": negative}


def _skill_payloads(artifact: SkillArtifact) -> Iterator[tuple[str, Any]]:
    payload = {"available_tools": sorted(sufficient_tools(artifact))}
    yield "completion", payload
    yield "recovery", payload


def _subagent_payloads(artifact: SubagentArtifact) -> Iterator[tuple[str, Any]]:
    # Raises CaseConstructionError, so it must stay outside the try below.
    undeclared_field = _undeclared_field(artifact)
    try:
        payload = {
            "input": build_schema_probe(artifact.input_schema),
            "success_output": build_schema_probe(artifact.output_schema),
            "failure_output": build_schema_probe(
                artifact.output_schema,
                alternate=True,
            ),
            "undeclared_state": {undeclared_field: SENTINEL},
        }
    except (KeyError, TypeError, ValueError) as error:
        raise CaseConstructionError(
            f"subagent {artifact.name} has no testable schema: {error}"
        ) from error
    for category in ("success", "failure", "isolation"):
        yield category, payload


def _undeclared_field(artifact: SubagentArtifact) -> str:
    """Name a parent state field the input schema does not declare.

    The isolation probe has to smuggle in something the schema never mentions,
    so a schema that already declares the sentinel field would make the probe
    test nothing.
    """

    declared = set(artifact.input_schema.get("properties", {}))
    if SENTINEL not in declared:
        return SENTINEL
    raise CaseConstructionError(
        f"subagent {artifact.name} declares the isolation probe field {SENTINEL}"
    )
