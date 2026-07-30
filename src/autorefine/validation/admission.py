"""Coordinate contract checks, replay, and snapshot admission."""

from __future__ import annotations

from dataclasses import dataclass, replace

from autorefine.artifacts.models import Artifact, artifact_kind
from autorefine.artifacts.repository import (
    ArtifactRepository,
    RepositorySnapshot,
)
from autorefine.extraction.models import ArtifactCandidate, LifecycleState

from .contract import ContractCase, ContractDecision, ContractGate
from .policy import DEFAULT_ADMISSION_POLICY, AdmissionPolicy
from .replay import (
    ReplayCase,
    ReplayDecision,
    ReplayGate,
    ReplayReport,
    ReplayRole,
    ReplaySuite,
    replay_case_binding,
    replay_case_from_binding,
)


@dataclass(frozen=True)
class PredecessorLink:
    """The active version a candidate revises, and what it inherited from it."""

    artifact_id: str
    version: int
    inherited_case_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "inherited_case_ids",
            tuple(self.inherited_case_ids),
        )


@dataclass(frozen=True)
class AdmissionDecision:
    accepted: bool
    candidate: ArtifactCandidate
    contract: ContractDecision
    replay: ReplayDecision | None
    replay_report: ReplayReport | None
    snapshot: RepositorySnapshot | None
    rejection_reasons: tuple[str, ...]
    bypassed_checks: tuple[str, ...] = ()
    suppressed_reasons: tuple[str, ...] = ()
    policy_fingerprint: str = ""
    predecessor: PredecessorLink | None = None
    artifact_version: int = 1


class AdmissionService:
    """Run both gates, then activate whatever the policy still lets through."""

    def __init__(
        self,
        repository: ArtifactRepository,
        contract_gate: ContractGate,
        replay_suite: ReplaySuite,
        replay_gate: ReplayGate | None = None,
        policy: AdmissionPolicy = DEFAULT_ADMISSION_POLICY,
    ) -> None:
        self._repository = repository
        self._contract_gate = contract_gate
        self._replay_suite = replay_suite
        self._replay_gate = replay_gate or ReplayGate.from_policy(policy)
        self._policy = policy

    @property
    def active_artifacts(self) -> tuple[Artifact, ...]:
        """Expose what is already deployed, so extraction can revise it.

        Read-only, because the repository advances only through admission.
        """

        return self._repository.active.bundle.all_artifacts

    def evaluate(
        self,
        candidate: ArtifactCandidate,
        contract_cases: tuple[ContractCase, ...],
        replay_cases: tuple[ReplayCase, ...],
    ) -> AdmissionDecision:
        if candidate.lifecycle_state is not LifecycleState.CANDIDATE:
            raise ValueError("Only candidate artifacts can be evaluated")
        artifact_type = artifact_kind(candidate.artifact)
        predecessor_artifact = self._predecessor(candidate)
        contract = self._contract_gate.evaluate(
            candidate.artifact,
            artifact_type,
            contract_cases,
        )
        if not contract.accepted and self._policy.contract_gate:
            # A revision refused at the contract gate never reaches replay, so it
            # has inherited nothing yet. Its lineage still belongs in the ledger,
            # or the entry reads as a brand-new artifact.
            return self._rejected(
                candidate,
                contract,
                None,
                None,
                predecessor=_predecessor_link(predecessor_artifact, ()),
                artifact_version=_next_version(predecessor_artifact),
            )
        own_cases = _resolve_replay_cases(
            candidate,
            replay_cases,
            require_preservation=self._policy.require_preservation,
        )
        inherited_cases = self._inherited_cases(predecessor_artifact, own_cases)
        predecessor = _predecessor_link(predecessor_artifact, inherited_cases)
        answerable_cases = (*inherited_cases, *own_cases)
        staged = self._repository.stage(
            candidate.candidate_id,
            candidate.artifact,
        )
        replay_report = self._replay_suite.run(
            self._applicable(own_cases, inherited_cases),
            self._repository.active.bundle,
            staged.bundle,
        )
        replay = self._replay_gate.evaluate(replay_report)
        if not replay.accepted and self._policy.replay_gate:
            return self._rejected(
                candidate,
                contract,
                replay,
                replay_report,
                predecessor=predecessor,
                artifact_version=staged.artifact.version,
            )
        snapshot = self._repository.activate(
            staged,
            replay_report.case_ids,
            # Bind every case the candidate answers to, not only the ones the
            # policy let run. The new evidence is authoritative about a case's
            # role, so a withheld case must still overwrite its predecessor's
            # binding, or the next revision inherits it back under a role this
            # version already retired.
            {
                case.case_id: replay_case_binding(case)
                for case in answerable_cases
            },
        )
        return AdmissionDecision(
            accepted=True,
            candidate=replace(
                candidate,
                lifecycle_state=LifecycleState.ACTIVE,
            ),
            contract=contract,
            replay=replay,
            replay_report=replay_report,
            snapshot=snapshot,
            rejection_reasons=(),
            bypassed_checks=self._policy.bypassed_checks,
            suppressed_reasons=self._suppressed_reasons(contract, replay),
            policy_fingerprint=self._policy.fingerprint,
            predecessor=predecessor,
            artifact_version=staged.artifact.version,
        )

    def _predecessor(self, candidate: ArtifactCandidate) -> Artifact | None:
        """Resolve the active version this candidate declared it revises.

        Lineage is symmetric: a declaration that names nothing active and an
        undeclared candidate whose slot is already taken are both wiring errors.
        Either one silently admitted would hand a live runtime slot to a caller
        that believed it was writing somewhere else.
        """

        active = self._repository.active.artifact(candidate.artifact.artifact_id)
        if not candidate.revises:
            if active is not None:
                raise ValueError(
                    f"Candidate {candidate.candidate_id} declares no predecessor "
                    f"but {active.artifact_id} is already active at version "
                    f"{active.version}"
                )
            return None
        if candidate.revises != candidate.artifact.artifact_id:
            # Unreachable from the pipeline, where the compiler derives the
            # artifact ID from this very field. Kept because a hand-built
            # candidate is the one caller that can pull the two apart.
            raise ValueError(
                f"Candidate {candidate.candidate_id} revises "
                f"{candidate.revises} but compiled artifact "
                f"{candidate.artifact.artifact_id}"
            )
        if active is None:
            raise ValueError(
                f"Candidate {candidate.candidate_id} revises an artifact that "
                f"is not active: {candidate.revises}"
            )
        active_kind = artifact_kind(active)
        if active_kind is not artifact_kind(candidate.artifact):
            # Artifact types are defined by runtime ownership, so moving a
            # behavior to another runtime introduces an artifact rather than
            # revising one.
            raise ValueError(
                f"Candidate {candidate.candidate_id} revises "
                f"{candidate.revises} as a "
                f"{artifact_kind(candidate.artifact).value} but it is active as "
                f"a {active_kind.value}"
            )
        return active

    def _inherited_cases(
        self,
        predecessor: Artifact | None,
        own_cases: tuple[ReplayCase, ...],
    ) -> tuple[ReplayCase, ...]:
        """Re-test a revision on the cases its predecessor already answers to.

        The candidate's own cases win any collision, so fresh evidence about a
        sample replaces the older verdict on it rather than competing with it.
        Collisions are resolved before any policy filtering, or a sample the
        revision re-labelled would come back carrying its predecessor's role.
        """

        if predecessor is None:
            return ()
        own_ids = {case.case_id for case in own_cases}
        bindings = self._repository.active.inherited_replay_bindings(
            predecessor.artifact_id
        )
        return tuple(
            replay_case_from_binding(case_id, binding)
            for case_id, binding in sorted(bindings.items())
            if case_id not in own_ids
        )

    def _applicable(
        self,
        own_cases: tuple[ReplayCase, ...],
        inherited_cases: tuple[ReplayCase, ...],
    ) -> tuple[ReplayCase, ...]:
        """Drop the cases the policy withholds, once, over the merged set.

        Dropping the preservation cases here, rather than only ignoring their
        verdict, is what makes the paper's "w/o Preservation Cases" condition a
        real removal of the preservation half of Eq.(4).
        """

        cases = (*own_cases, *inherited_cases)
        if self._policy.require_preservation:
            return cases
        return tuple(
            case for case in cases if case.role is not ReplayRole.PRESERVATION
        )

    def _rejected(
        self,
        candidate: ArtifactCandidate,
        contract: ContractDecision,
        replay: ReplayDecision | None,
        replay_report: ReplayReport | None,
        predecessor: PredecessorLink | None,
        artifact_version: int,
    ) -> AdmissionDecision:
        """Attribute the rejection to the gates that still hold blocking power."""

        reasons: list[str] = []
        if self._policy.contract_gate:
            reasons.extend(contract.rejection_reasons)
        if replay is not None and self._policy.replay_gate:
            reasons.extend(replay.rejection_reasons)
        return AdmissionDecision(
            accepted=False,
            candidate=replace(
                candidate,
                lifecycle_state=LifecycleState.REJECTED,
            ),
            contract=contract,
            replay=replay,
            replay_report=replay_report,
            snapshot=None,
            rejection_reasons=tuple(reasons),
            bypassed_checks=self._policy.bypassed_checks,
            suppressed_reasons=self._suppressed_reasons(contract, replay),
            policy_fingerprint=self._policy.fingerprint,
            predecessor=predecessor,
            artifact_version=artifact_version,
        )

    def _suppressed_reasons(
        self,
        contract: ContractDecision,
        replay: ReplayDecision | None,
    ) -> tuple[str, ...]:
        """Keep a bypassed gate's verdict in the ledger without acting on it."""

        reasons: list[str] = []
        if not self._policy.contract_gate:
            reasons.extend(
                f"contract:{reason}" for reason in contract.rejection_reasons
            )
        if replay is not None and not self._policy.replay_gate:
            reasons.extend(f"replay:{reason}" for reason in replay.rejection_reasons)
        return tuple(reasons)


def _predecessor_link(
    predecessor: Artifact | None,
    inherited_cases: tuple[ReplayCase, ...],
) -> PredecessorLink | None:
    if predecessor is None:
        return None
    return PredecessorLink(
        artifact_id=predecessor.artifact_id,
        version=predecessor.version,
        inherited_case_ids=tuple(case.case_id for case in inherited_cases),
    )


def _next_version(predecessor: Artifact | None) -> int:
    return 1 if predecessor is None else predecessor.version + 1


def _resolve_replay_cases(
    candidate: ArtifactCandidate,
    replay_cases: tuple[ReplayCase, ...],
    *,
    require_preservation: bool,
) -> tuple[ReplayCase, ...]:
    """Check that the cases bind the candidate's evidence.

    The full set is returned even when the policy will withhold part of it, so
    that collisions with inherited cases can be resolved on identity before any
    filtering narrows the set.
    """

    expected_by_role = {
        ReplayRole.CORRECTION: set(candidate.correction_evidence),
        ReplayRole.PRESERVATION: set(candidate.preservation_evidence),
    }
    covered_roles = (
        set(expected_by_role)
        if require_preservation
        else {ReplayRole.CORRECTION}
    )
    covered_by_role: dict[ReplayRole, set[str]] = {
        ReplayRole.CORRECTION: set(),
        ReplayRole.PRESERVATION: set(),
    }
    for case in replay_cases:
        if not case.evidence_refs:
            raise ValueError(
                f"Replay case {case.case_id} must bind candidate evidence"
            )
        references = set(case.evidence_refs)
        expected = expected_by_role[case.role]
        unrelated = references - expected
        if unrelated:
            raise ValueError(
                f"Replay case {case.case_id} references unrelated evidence: "
                + ", ".join(sorted(unrelated))
            )
        covered_by_role[case.role].update(references)
    missing = []
    for role in covered_roles:
        missing.extend(
            f"{role.value}:{reference}"
            for reference in sorted(expected_by_role[role] - covered_by_role[role])
        )
    if missing:
        raise ValueError(
            "Replay cases do not cover candidate evidence: "
            + ", ".join(sorted(missing))
        )
    return replay_cases
