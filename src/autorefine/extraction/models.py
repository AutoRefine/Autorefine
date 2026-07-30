"""Evidence and compilation records used by extraction experiments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any

from autorefine.artifacts.models import (
    Artifact,
    ArtifactKind,
    freeze_json_value,
)


class RecordOutcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"


class EvidenceRole(str, Enum):
    CORRECTION = "correction"
    PRESERVATION = "preservation"


class LifecycleState(str, Enum):
    CANDIDATE = "candidate"
    DEFERRED = "deferred"
    ACTIVE = "active"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"
    ROLLED_BACK = "rolled_back"


class ClosureDimension(str, Enum):
    OBSERVATION = "observation"
    STATE = "state"
    DECISION = "decision"
    COMPLETION = "completion"
    STRUCTURE = "structure"


@dataclass(frozen=True)
class EvidenceSpan:
    record_id: str
    span_id: str
    content: str
    outcome: RecordOutcome
    position: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.position is not None and (
            isinstance(self.position, bool) or not isinstance(self.position, int)
        ):
            raise TypeError("Evidence span position must be an integer")
        if self.position is not None and self.position < 0:
            raise ValueError("Evidence span position must not be negative")
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))

    @property
    def ref(self) -> str:
        return f"{self.record_id}:{self.span_id}"


@dataclass(frozen=True)
class TrajectoryRecord:
    record_id: str
    outcome: RecordOutcome
    spans: tuple[EvidenceSpan, ...]
    task: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "spans",
            tuple(
                replace(span, position=index)
                if span.position is None
                else span
                for index, span in enumerate(self.spans)
            ),
        )
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))
        if any(span.record_id != self.record_id for span in self.spans):
            raise ValueError("All spans must belong to their trajectory record")
        if any(span.outcome is not self.outcome for span in self.spans):
            raise ValueError("All span outcomes must match their trajectory record")
        positions = tuple(span.position for span in self.spans)
        if len(positions) != len(set(positions)):
            raise ValueError("Evidence span positions must be unique")
        if positions != tuple(sorted(positions)):
            raise ValueError("Evidence span positions must be strictly increasing")


@dataclass(frozen=True)
class StateRequirement:
    name: str
    lifetime: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("State requirement name must not be empty")
        if not self.lifetime.strip():
            raise ValueError("State requirement lifetime must not be empty")

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.lifetime}"


SPECIFICATION_EVIDENCE_FIELDS = (
    "activation",
    "objective",
    "required_observations",
    "state_requirements",
    "dependent_decisions",
    "completion_condition",
)


@dataclass(frozen=True)
class InterventionSpecification:
    specification_id: str
    activation: Mapping[str, Any]
    objective: str
    required_observations: tuple[str, ...]
    state_requirements: tuple[StateRequirement, ...]
    dependent_decisions: tuple[str, ...]
    completion_condition: str
    correction_evidence: tuple[str, ...]
    preservation_evidence: tuple[str, ...]
    field_evidence: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    declared_artifact_type: ArtifactKind | None = None
    revises: str = ""
    """Artifact this specification revises, empty when it introduces a new one.

    Lineage is declared rather than inferred. Guessing it from a generated name
    or from an activation scope would both merge two unrelated interventions that
    happen to collide and split one intervention whose name drifted, and either
    mistake silently rewrites which artifact owns a runtime slot.
    """

    @property
    def evidence_refs(self) -> frozenset[str]:
        return frozenset(
            (*self.correction_evidence, *self.preservation_evidence)
            + tuple(
                reference
                for references in self.field_evidence.values()
                for reference in references
            )
        )

    def evidence_for(self, field_name: str) -> tuple[str, ...]:
        return self.field_evidence[field_name]

    def __post_init__(self) -> None:
        object.__setattr__(self, "activation", freeze_json_value(self.activation))
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))
        object.__setattr__(
            self,
            "required_observations",
            tuple(self.required_observations),
        )
        object.__setattr__(
            self,
            "state_requirements",
            tuple(self.state_requirements),
        )
        object.__setattr__(
            self,
            "dependent_decisions",
            tuple(self.dependent_decisions),
        )
        object.__setattr__(
            self,
            "correction_evidence",
            tuple(self.correction_evidence),
        )
        object.__setattr__(
            self,
            "preservation_evidence",
            tuple(self.preservation_evidence),
        )
        supplied_field_evidence = dict(self.field_evidence)
        unknown_fields = set(supplied_field_evidence) - set(
            SPECIFICATION_EVIDENCE_FIELDS
        )
        if unknown_fields:
            raise ValueError(
                "Unknown specification evidence fields: "
                + ", ".join(sorted(unknown_fields))
            )
        default_evidence = (
            *self.correction_evidence,
            *self.preservation_evidence,
        )
        normalized_field_evidence = {
            field_name: tuple(
                str(reference).strip()
                for reference in supplied_field_evidence.get(
                    field_name,
                    default_evidence,
                )
                if str(reference).strip()
            )
            for field_name in SPECIFICATION_EVIDENCE_FIELDS
        }
        if any(not references for references in normalized_field_evidence.values()):
            raise ValueError("Each specification field requires evidence")
        object.__setattr__(
            self,
            "field_evidence",
            freeze_json_value(normalized_field_evidence),
        )
        if not self.objective.strip():
            raise ValueError("Intervention objective must not be empty")
        if not self.completion_condition.strip():
            raise ValueError("Completion condition must not be empty")
        if not self.correction_evidence:
            raise ValueError("At least one correction evidence span is required")
        if not self.preservation_evidence:
            raise ValueError("At least one preservation evidence span is required")
        if self.declared_artifact_type is not None and not isinstance(
            self.declared_artifact_type, ArtifactKind
        ):
            raise TypeError("declared_artifact_type must be an ArtifactKind")


@dataclass(frozen=True)
class BoundaryCoverage:
    observations: tuple[str, ...]
    state_variables: tuple[str, ...]
    decisions: tuple[str, ...]
    completion: bool
    evidence: Mapping[ClosureDimension, tuple[str, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "observations", tuple(self.observations))
        object.__setattr__(self, "state_variables", tuple(self.state_variables))
        object.__setattr__(self, "decisions", tuple(self.decisions))
        object.__setattr__(
            self,
            "evidence",
            freeze_json_value(
                {
                    dimension: tuple(references)
                    for dimension, references in self.evidence.items()
                }
            ),
        )


@dataclass(frozen=True)
class BoundaryProposal:
    artifact_type: ArtifactKind
    artifact: Artifact
    coverage: BoundaryCoverage


@dataclass(frozen=True)
class ClosureCheck:
    dimension: ClosureDimension
    closed: bool
    missing: tuple[str, ...] = ()
    invalid_evidence: tuple[str, ...] = ()

    @property
    def witness(self) -> str:
        details = (*self.missing, *self.invalid_evidence)
        return f"{self.dimension.value}: " + (
            ", ".join(details) if details else "not closed"
        )


@dataclass(frozen=True)
class ClosureReport:
    checks: tuple[ClosureCheck, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "checks", tuple(self.checks))

    @property
    def closed(self) -> bool:
        return bool(self.checks) and all(check.closed for check in self.checks)

    @property
    def witnesses(self) -> tuple[str, ...]:
        return tuple(check.witness for check in self.checks if not check.closed)


@dataclass(frozen=True)
class CompilationAttempt:
    artifact_type: ArtifactKind
    report: ClosureReport


@dataclass(frozen=True)
class ArtifactCandidate:
    candidate_id: str
    specification_id: str
    artifact: Artifact
    attempts: tuple[CompilationAttempt, ...]
    correction_evidence: tuple[str, ...]
    preservation_evidence: tuple[str, ...]
    lifecycle_state: LifecycleState = LifecycleState.CANDIDATE
    revises: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "attempts", tuple(self.attempts))
        object.__setattr__(
            self,
            "correction_evidence",
            tuple(self.correction_evidence),
        )
        object.__setattr__(
            self,
            "preservation_evidence",
            tuple(self.preservation_evidence),
        )


@dataclass(frozen=True)
class DeferredIntervention:
    specification_id: str
    attempts: tuple[CompilationAttempt, ...]
    reason: str
    lifecycle_state: LifecycleState = LifecycleState.DEFERRED


CompilationResult = ArtifactCandidate | DeferredIntervention


@dataclass(frozen=True)
class AnalysisDeferral:
    """One proposed cluster or record the controller refused to accept."""

    reason: str
    proposed_cluster_id: str | None = None
    record_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "record_ids", tuple(self.record_ids))
        if not self.reason.strip():
            raise ValueError("Analysis deferral reason must not be empty")


@dataclass(frozen=True)
class NegativeBoundary:
    """A near-miss record the accepted activation must leave untouched.

    These records are the second source of preservation cases: the paper pairs
    neighboring successes with negative-boundary cases in which the artifact
    must not change already-correct behavior.
    """

    cluster_id: str
    record_id: str
    reason: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.cluster_id.strip():
            raise ValueError("Negative boundary cluster_id must not be empty")
        if not self.record_id.strip():
            raise ValueError("Negative boundary record_id must not be empty")
        if not self.reason.strip():
            raise ValueError("Negative boundary reason must not be empty")


@dataclass(frozen=True)
class AnalysisReport:
    """Accepted clusters and refused clusters from a single trajectory batch.

    Deferral granularity is per proposed cluster, so one unusable cluster no
    longer discards the rest of the batch. ``negative_boundaries`` keeps the
    verified near-misses of the accepted clusters, which is what licenses their
    spans to appear as preservation evidence.
    """

    specifications: tuple[InterventionSpecification, ...] = ()
    deferrals: tuple[AnalysisDeferral, ...] = ()
    negative_boundaries: tuple[NegativeBoundary, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "specifications", tuple(self.specifications))
        object.__setattr__(self, "deferrals", tuple(self.deferrals))
        object.__setattr__(
            self,
            "negative_boundaries",
            tuple(self.negative_boundaries),
        )
        if not self.specifications and not self.deferrals:
            raise ValueError("Empty analysis requires an explicit deferral")
        specification_ids = [
            specification.specification_id for specification in self.specifications
        ]
        if len(specification_ids) != len(set(specification_ids)):
            raise ValueError("Accepted specification IDs must be unique")


@dataclass(frozen=True)
class ExtractionReport:
    specifications: tuple[InterventionSpecification, ...]
    results: tuple[CompilationResult, ...]
    analyzer_error: str | None = None
    analysis: AnalysisReport | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "specifications", tuple(self.specifications))
        object.__setattr__(self, "results", tuple(self.results))
