"""Deterministic controller over the analyzer's proposed record clusters.

The structured analyzer supplies the semantic judgments of paper Eq.(5) --
whether two records share an observable activation and corrective objective,
and whether their state, decisions, and completion are non-conflicting. This
module decides mechanically whether a proposed cluster may become an
intervention specification. It verifies pairwise membership, citation validity,
and explicit conflicts, and it refuses to invent a missing trigger or to settle
a semantic disagreement: an unsupported cluster is deferred, never repaired.

A malformed response is a batch-level parse error. A well-formed but ungrounded
descriptor or cluster is deferred on its own, leaving the rest of the batch
usable.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from autorefine.artifacts.models import freeze_json_value

from .models import (
    AnalysisDeferral,
    AnalysisReport,
    EvidenceSpan,
    InterventionSpecification,
    NegativeBoundary,
    RecordOutcome,
    StateRequirement,
    TrajectoryRecord,
)

_COMPATIBILITY_PREDICATES = (
    ("activation_equivalent", "activation meanings differ"),
    ("objective_equivalent", "corrective objectives differ"),
    ("state_compatible", "state requirements conflict"),
    ("decision_completion_compatible", "decisions or completion conflict"),
)


@dataclass(frozen=True)
class RecordDescriptor:
    """Evidence-linked descriptor q_i for one trajectory record."""

    record_id: str
    activation: Mapping[str, Any]
    objective: str
    state_requirements: tuple[StateRequirement, ...]
    dependent_decisions: tuple[str, ...]
    completion_condition: str
    evidence_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "activation", freeze_json_value(self.activation))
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
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if not self.record_id.strip():
            raise ValueError("Descriptor record_id must not be empty")
        if not self.activation:
            raise ValueError("Descriptor activation must not be empty")
        if not self.objective.strip():
            raise ValueError("Descriptor objective must not be empty")
        if not self.completion_condition.strip():
            raise ValueError("Descriptor completion condition must not be empty")
        if not self.evidence_refs:
            raise ValueError("Descriptor must cite at least one evidence span")

    @property
    def state_refs(self) -> frozenset[str]:
        return frozenset(item.ref for item in self.state_requirements)


@dataclass(frozen=True)
class CompatibilityJudgment:
    """One analyzer judgment of g(i, j) from paper Eq.(5)."""

    left_record_id: str
    right_record_id: str
    activation_equivalent: bool
    objective_equivalent: bool
    state_compatible: bool
    decision_completion_compatible: bool
    evidence_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        if self.left_record_id == self.right_record_id:
            raise ValueError("Compatibility judgments must compare distinct records")
        if not self.evidence_refs:
            raise ValueError("Compatibility judgments must cite evidence")

    @property
    def pair(self) -> tuple[str, str]:
        return _pair_key(self.left_record_id, self.right_record_id)

    def failed_predicates(self) -> tuple[str, ...]:
        return tuple(
            message
            for name, message in _COMPATIBILITY_PREDICATES
            if not getattr(self, name)
        )


@dataclass(frozen=True)
class ProposedCluster:
    cluster_id: str
    record_ids: tuple[str, ...]
    specification: InterventionSpecification

    def __post_init__(self) -> None:
        object.__setattr__(self, "record_ids", tuple(self.record_ids))
        if not self.cluster_id.strip():
            raise ValueError("Cluster ID must not be empty")


@dataclass(frozen=True)
class ClusterProposal:
    """Everything the structured analyzer emits for one trajectory batch."""

    descriptors: tuple[RecordDescriptor, ...] = ()
    clusters: tuple[ProposedCluster, ...] = ()
    compatibility: tuple[CompatibilityJudgment, ...] = ()
    negative_boundaries: tuple[NegativeBoundary, ...] = ()
    deferral_reason: str = ""
    parse_deferrals: tuple[AnalysisDeferral, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "descriptors", tuple(self.descriptors))
        object.__setattr__(self, "clusters", tuple(self.clusters))
        object.__setattr__(self, "compatibility", tuple(self.compatibility))
        object.__setattr__(
            self,
            "negative_boundaries",
            tuple(self.negative_boundaries),
        )
        object.__setattr__(self, "parse_deferrals", tuple(self.parse_deferrals))
        cluster_ids = [cluster.cluster_id for cluster in self.clusters]
        if len(cluster_ids) != len(set(cluster_ids)):
            raise ValueError("Proposed cluster IDs must be unique")


def review_clusters(
    proposal: ClusterProposal,
    records: Sequence[TrajectoryRecord],
    active_artifact_ids: Sequence[str] = (),
) -> AnalysisReport:
    """Accept only the clusters that survive every mechanical check.

    ``active_artifact_ids`` is what a ``revises`` declaration is checked against.
    Without it the field is the one model-supplied reference that reaches artifact
    identity unverified, and a hallucinated ID would only surface at admission,
    recorded there as a wiring error rather than as an analyzer deferral.
    """

    known_artifact_ids = frozenset(active_artifact_ids)
    record_index = _index_records(records)
    evidence_index = _index_evidence(records)
    descriptors, deferrals = _review_descriptors(
        proposal.descriptors,
        record_index,
        evidence_index,
    )
    deferrals = [*proposal.parse_deferrals, *deferrals]
    judgments = _index_judgments(proposal.compatibility)
    negatives = _index_negative_boundaries(proposal)
    reasons_by_cluster = {
        cluster.cluster_id: _cluster_reasons(
            cluster,
            descriptors,
            record_index,
            judgments,
            evidence_index,
            negatives.get(cluster.cluster_id, ()),
            known_artifact_ids,
        )
        for cluster in proposal.clusters
    }
    _add_overlap_reasons(proposal.clusters, reasons_by_cluster)
    accepted: list[InterventionSpecification] = []
    boundaries: list[NegativeBoundary] = []
    accounted: set[str] = set()
    for cluster in proposal.clusters:
        cluster_reasons = reasons_by_cluster[cluster.cluster_id]
        if cluster_reasons:
            deferrals.append(
                AnalysisDeferral(
                    reason="; ".join(cluster_reasons),
                    proposed_cluster_id=cluster.cluster_id,
                    record_ids=cluster.record_ids,
                )
            )
        else:
            accepted.append(cluster.specification)
            boundaries.extend(negatives.get(cluster.cluster_id, ()))
        accounted.update(cluster.record_ids)
    accounted.update(boundary.record_id for boundary in boundaries)
    accounted.update(
        record_id for deferral in deferrals for record_id in deferral.record_ids
    )
    if proposal.deferral_reason:
        # Keep the analyzer's own account of what it gave up on, even when other
        # clusters were accepted.
        deferrals.append(AnalysisDeferral(proposal.deferral_reason))
    deferrals.extend(
        AnalysisDeferral(
            reason=(
                "record was described but placed in no cluster"
                if record_id in descriptors
                else "record was not described by the analyzer"
            ),
            record_ids=(record_id,),
        )
        for record_id in sorted(set(record_index) - accounted)
    )
    if not accepted and not deferrals:
        deferrals.append(
            AnalysisDeferral("Analyzer proposed no evidence-supported cluster")
        )
    return AnalysisReport(
        specifications=tuple(accepted),
        deferrals=tuple(deferrals),
        negative_boundaries=tuple(boundaries),
    )


def _review_descriptors(
    descriptors: Sequence[RecordDescriptor],
    record_index: Mapping[str, TrajectoryRecord],
    evidence_index: Mapping[str, EvidenceSpan],
) -> tuple[dict[str, RecordDescriptor], list[AnalysisDeferral]]:
    grounded: dict[str, RecordDescriptor] = {}
    deferrals: list[AnalysisDeferral] = []
    seen: set[str] = set()
    for descriptor in descriptors:
        if descriptor.record_id in seen:
            raise ValueError(f"Duplicate record descriptor: {descriptor.record_id}")
        seen.add(descriptor.record_id)
        reasons: list[str] = []
        if descriptor.record_id not in record_index:
            reasons.append("descriptor references an unknown record")
        reasons.extend(
            _citation_reasons(
                descriptor.evidence_refs,
                evidence_index,
                owner="descriptor",
                allowed_record_ids={descriptor.record_id},
            )
        )
        if reasons:
            deferrals.append(
                AnalysisDeferral(
                    reason="; ".join(reasons),
                    record_ids=(descriptor.record_id,),
                )
            )
        else:
            grounded[descriptor.record_id] = descriptor
    return grounded, deferrals


def _cluster_reasons(
    cluster: ProposedCluster,
    descriptors: Mapping[str, RecordDescriptor],
    record_index: Mapping[str, TrajectoryRecord],
    judgments: Mapping[tuple[str, str], CompatibilityJudgment],
    evidence_index: Mapping[str, EvidenceSpan],
    negatives: Sequence[NegativeBoundary],
    known_artifact_ids: frozenset[str],
) -> list[str]:
    member_ids = cluster.record_ids
    if not member_ids:
        return ["cluster has no member records"]
    reasons: list[str] = []
    if len(set(member_ids)) != len(member_ids):
        reasons.append("cluster repeats a member record")
    unknown = sorted(set(member_ids) - set(record_index))
    if unknown:
        reasons.append("cluster references unknown records: " + ", ".join(unknown))
    ungrounded = sorted(set(member_ids) - set(descriptors) - set(unknown))
    if ungrounded:
        reasons.append(
            "cluster members lack a grounded descriptor: " + ", ".join(ungrounded)
        )
    if reasons:
        return reasons
    members = tuple(descriptors[record_id] for record_id in member_ids)
    reasons.extend(_pairwise_reasons(members, judgments, evidence_index))
    reasons.extend(_state_conflict_reasons(members))
    reasons.extend(
        _negative_boundary_reasons(cluster, negatives, descriptors, record_index)
    )
    reasons.extend(_derivation_reasons(cluster.specification, members))
    reasons.extend(
        _specification_evidence_reasons(
            cluster.specification,
            frozenset(member_ids),
            frozenset(boundary.record_id for boundary in negatives),
            evidence_index,
        )
    )
    revises = cluster.specification.revises
    if revises and revises not in known_artifact_ids:
        reasons.append(
            f"cluster revises an artifact that is not active: {revises}"
        )
    return reasons


def _pairwise_reasons(
    members: Sequence[RecordDescriptor],
    judgments: Mapping[tuple[str, str], CompatibilityJudgment],
    evidence_index: Mapping[str, EvidenceSpan],
) -> list[str]:
    reasons: list[str] = []
    for left, right in combinations(members, 2):
        pair = _pair_key(left.record_id, right.record_id)
        judgment = judgments.get(pair)
        label = f"{pair[0]} and {pair[1]}"
        if judgment is None:
            reasons.append(f"missing compatibility judgment for {label}")
            continue
        reasons.extend(
            f"{label}: {message}" for message in judgment.failed_predicates()
        )
        reasons.extend(
            f"{label}: {reason}"
            for reason in _citation_reasons(
                judgment.evidence_refs,
                evidence_index,
                owner="compatibility judgment",
                allowed_record_ids=frozenset(pair),
            )
        )
    return reasons


def _state_conflict_reasons(members: Sequence[RecordDescriptor]) -> list[str]:
    """Catch state conflicts mechanically, whatever the analyzer judged."""

    lifetimes: dict[str, set[str]] = {}
    for descriptor in members:
        for requirement in descriptor.state_requirements:
            lifetimes.setdefault(requirement.name, set()).add(requirement.lifetime)
    return [
        f"state {name} is declared with conflicting lifetimes: "
        + ", ".join(sorted(values))
        for name, values in sorted(lifetimes.items())
        if len(values) > 1
    ]


def _negative_boundary_reasons(
    cluster: ProposedCluster,
    negatives: Sequence[NegativeBoundary],
    descriptors: Mapping[str, RecordDescriptor],
    record_index: Mapping[str, TrajectoryRecord],
) -> list[str]:
    """Require every declared near-miss to be checkable and actually excluded.

    An unverifiable boundary defers the cluster: without a grounded descriptor
    there is nothing to compare the activation against, and treating that as
    "no conflict" would let the analyzer disarm any boundary by omitting the
    record it just flagged.
    """

    reasons: list[str] = []
    members = frozenset(cluster.record_ids)
    activation = _canonical(cluster.specification.activation)
    for boundary in negatives:
        if boundary.record_id in members:
            reasons.append(
                f"negative boundary {boundary.record_id} is also a cluster member"
            )
            continue
        if boundary.record_id not in record_index:
            reasons.append(
                f"negative boundary {boundary.record_id} references an unknown record"
            )
            continue
        descriptor = descriptors.get(boundary.record_id)
        if descriptor is None:
            reasons.append(
                f"negative boundary {boundary.record_id} has no grounded descriptor "
                "to check against the cluster activation"
            )
        elif _canonical(descriptor.activation) == activation:
            # Choosing a narrower activation is a semantic decision the
            # controller refuses to make on the analyzer's behalf, so a shared
            # activation leaves omitting the cluster as the only outcome.
            reasons.append(
                f"negative boundary {boundary.record_id} shares the cluster "
                "activation, so the cluster must be omitted"
            )
    return reasons


def _derivation_reasons(
    specification: InterventionSpecification,
    members: Sequence[RecordDescriptor],
) -> list[str]:
    """Require the merged fields and member descriptors to agree both ways.

    Checking only that the specification adds nothing would leave the analyzer
    free to drop a member's state or decision, and a specification with no state
    is exactly what lets a Rule look closed. Under non-conflicting lifetimes the
    union is the one well-defined aggregate, so requiring it settles nothing
    semantic.
    """

    reasons: list[str] = []
    if _canonical(specification.activation) not in {
        _canonical(descriptor.activation) for descriptor in members
    }:
        reasons.append("cluster activation is not derived from a member descriptor")
    if specification.objective not in {
        descriptor.objective for descriptor in members
    }:
        reasons.append("cluster objective is not derived from a member descriptor")
    if specification.completion_condition not in {
        descriptor.completion_condition for descriptor in members
    }:
        reasons.append(
            "cluster completion condition is not derived from a member descriptor"
        )
    described_state = frozenset().union(
        *(descriptor.state_refs for descriptor in members)
    )
    declared_state = {item.ref for item in specification.state_requirements}
    reasons.extend(
        _symmetry_reasons(declared_state, described_state, "state")
    )
    described_decisions = frozenset().union(
        *(frozenset(descriptor.dependent_decisions) for descriptor in members)
    )
    reasons.extend(
        _symmetry_reasons(
            set(specification.dependent_decisions),
            described_decisions,
            "decisions",
        )
    )
    return reasons


def _symmetry_reasons(
    declared: set[str],
    described: frozenset[str],
    label: str,
) -> list[str]:
    reasons: list[str] = []
    added = sorted(declared - described)
    if added:
        reasons.append(f"cluster declares undescribed {label}: " + ", ".join(added))
    dropped = sorted(described - declared)
    if dropped:
        reasons.append(f"cluster drops member {label}: " + ", ".join(dropped))
    return reasons


def _specification_evidence_reasons(
    specification: InterventionSpecification,
    member_ids: frozenset[str],
    boundary_ids: frozenset[str],
    evidence_index: Mapping[str, EvidenceSpan],
) -> list[str]:
    """Scope each evidence channel to the records that may license it.

    Preservation evidence is the one channel that reaches past the members: the
    paper pairs neighboring successes with negative-boundary cases, so a span
    from a flagged near-miss belongs here and nowhere else.
    """

    field_refs = tuple(
        sorted(
            {
                reference
                for references in specification.field_evidence.values()
                for reference in references
            }
        )
    )
    reasons = _citation_reasons(
        field_refs,
        evidence_index,
        owner="cluster field",
        allowed_record_ids=member_ids,
    )
    reasons.extend(
        _citation_reasons(
            specification.correction_evidence,
            evidence_index,
            owner="cluster correction",
            allowed_record_ids=member_ids,
        )
    )
    reasons.extend(
        _citation_reasons(
            specification.preservation_evidence,
            evidence_index,
            owner="cluster preservation",
            allowed_record_ids=member_ids | boundary_ids,
        )
    )
    reasons.extend(
        _role_reasons(
            specification.correction_evidence,
            evidence_index,
            RecordOutcome.FAILURE,
            "correction",
        )
    )
    reasons.extend(
        _role_reasons(
            specification.preservation_evidence,
            evidence_index,
            RecordOutcome.SUCCESS,
            "preservation",
        )
    )
    return reasons


def _role_reasons(
    references: Sequence[str],
    evidence_index: Mapping[str, EvidenceSpan],
    expected: RecordOutcome,
    role: str,
) -> list[str]:
    invalid = sorted(
        reference
        for reference in references
        if reference in evidence_index
        and evidence_index[reference].outcome is not expected
    )
    if not invalid:
        return []
    return [
        f"{role} evidence must cite {expected.value} records: " + ", ".join(invalid)
    ]


def _citation_reasons(
    references: Sequence[str],
    evidence_index: Mapping[str, EvidenceSpan],
    *,
    owner: str,
    allowed_record_ids: frozenset[str] | set[str],
) -> list[str]:
    reasons: list[str] = []
    unknown = sorted(set(references) - set(evidence_index))
    if unknown:
        reasons.append(f"{owner} cites unresolved evidence: " + ", ".join(unknown))
    outside = sorted(
        reference
        for reference in references
        if reference in evidence_index
        and evidence_index[reference].record_id not in allowed_record_ids
    )
    if outside:
        reasons.append(
            f"{owner} cites evidence outside its records: " + ", ".join(outside)
        )
    return reasons


def _add_overlap_reasons(
    clusters: Sequence[ProposedCluster],
    reasons_by_cluster: dict[str, list[str]],
) -> None:
    """Keep accepted clusters disjoint in records and specification IDs."""

    record_owners: dict[str, list[str]] = {}
    specification_owners: dict[str, list[str]] = {}
    for cluster in clusters:
        if reasons_by_cluster[cluster.cluster_id]:
            continue
        for record_id in cluster.record_ids:
            record_owners.setdefault(record_id, []).append(cluster.cluster_id)
        specification_owners.setdefault(
            cluster.specification.specification_id, []
        ).append(cluster.cluster_id)
    for record_id, owners in sorted(record_owners.items()):
        if len(owners) > 1:
            for cluster_id in owners:
                reasons_by_cluster[cluster_id].append(
                    f"record {record_id} is claimed by clusters "
                    + ", ".join(sorted(owners))
                )
    for specification_id, owners in sorted(specification_owners.items()):
        if len(owners) > 1:
            for cluster_id in owners:
                reasons_by_cluster[cluster_id].append(
                    f"specification {specification_id} is claimed by clusters "
                    + ", ".join(sorted(owners))
                )


def _index_records(
    records: Sequence[TrajectoryRecord],
) -> dict[str, TrajectoryRecord]:
    """Reject a caller-supplied batch that cannot be indexed by record.

    Duplicate record IDs are the caller's error, not the analyzer's, so they are
    caught here where the message can say so.
    """

    index: dict[str, TrajectoryRecord] = {}
    for record in records:
        if record.record_id in index:
            raise ValueError(
                f"Trajectory batch repeats record {record.record_id}"
            )
        index[record.record_id] = record
    return index


def _index_evidence(
    records: Sequence[TrajectoryRecord],
) -> dict[str, EvidenceSpan]:
    index: dict[str, EvidenceSpan] = {}
    for record in records:
        for span in record.spans:
            if span.ref in index:
                raise ValueError(f"Duplicate evidence reference: {span.ref}")
            index[span.ref] = span
    return index


def _index_judgments(
    judgments: Sequence[CompatibilityJudgment],
) -> dict[tuple[str, str], CompatibilityJudgment]:
    index: dict[tuple[str, str], CompatibilityJudgment] = {}
    for judgment in judgments:
        if judgment.pair in index:
            raise ValueError(
                "Duplicate compatibility judgment for "
                f"{judgment.pair[0]} and {judgment.pair[1]}"
            )
        index[judgment.pair] = judgment
    return index


def _index_negative_boundaries(
    proposal: ClusterProposal,
) -> dict[str, tuple[NegativeBoundary, ...]]:
    known = {cluster.cluster_id for cluster in proposal.clusters}
    index: dict[str, list[NegativeBoundary]] = {}
    for boundary in proposal.negative_boundaries:
        if boundary.cluster_id not in known:
            raise ValueError(
                f"Negative boundary references unknown cluster: {boundary.cluster_id}"
            )
        index.setdefault(boundary.cluster_id, []).append(boundary)
    return {
        cluster_id: tuple(boundaries)
        for cluster_id, boundaries in index.items()
    }


def _pair_key(left: str, right: str) -> tuple[str, str]:
    return (left, right) if left <= right else (right, left)


def _canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
