"""Domain-neutral orchestration from trajectories to active artifacts."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from autorefine.extraction import (
    AnalysisDeferral,
    ArtifactCandidate,
    DeferredIntervention,
    ExtractionPipeline,
    TrajectoryRecord,
)
from autorefine.validation import (
    AdmissionService,
    CaseConstructionError,
    ContractCase,
    ReplayCase,
    replay_case_binding,
)

from .models import CheckpointStatus, LifecycleCheckpoint, LifecycleRun


class ContractCaseSource(Protocol):
    """The contract half of an :class:`AdmissionCaseBuilder`."""

    def build_contract_cases(
        self,
        candidate: ArtifactCandidate,
    ) -> Iterable[ContractCase]:
        """Build representation-specific contract checks."""


class ReplayCaseSource(Protocol):
    """The replay half of an :class:`AdmissionCaseBuilder`."""

    def build_replay_cases(
        self,
        candidate: ArtifactCandidate,
    ) -> Iterable[ReplayCase]:
        """Build correction and preservation replay checks."""


class AdmissionCaseBuilder(ContractCaseSource, ReplayCaseSource, Protocol):
    """Translate a generic candidate into executable validation cases."""


class CompositeAdmissionCaseBuilder:
    """Join the two halves of admission, which come from different layers.

    Contract probes are read off the artifact's own declared boundary, while
    replay cases can only be built by whoever owns the dataset the evidence came
    from. Composing them here keeps this package free of any benchmark import.
    """

    def __init__(
        self,
        contract_source: ContractCaseSource,
        replay_source: ReplayCaseSource,
    ) -> None:
        self._contract_source = contract_source
        self._replay_source = replay_source

    def build_contract_cases(
        self,
        candidate: ArtifactCandidate,
    ) -> Iterable[ContractCase]:
        return self._contract_source.build_contract_cases(candidate)

    def build_replay_cases(
        self,
        candidate: ArtifactCandidate,
    ) -> Iterable[ReplayCase]:
        return self._replay_source.build_replay_cases(candidate)


class LifecycleExperiment:
    """Run extraction, validation, and repository promotion as one audit trail."""

    def __init__(
        self,
        extraction_pipeline: ExtractionPipeline,
        admission_service: AdmissionService,
        case_builder: AdmissionCaseBuilder,
    ) -> None:
        self._extraction_pipeline = extraction_pipeline
        self._admission_service = admission_service
        self._case_builder = case_builder

    def run(self, records: Iterable[TrajectoryRecord]) -> LifecycleRun:
        """Process records in extraction order and checkpoint every outcome.

        The active inventory is read once, before extraction, so an artifact
        activated by this batch is invisible to the analyzer that proposed it.
        That is the intended granularity: revision is a decision about deployed
        behavior, and one batch observes one deployed state.
        """

        record_tuple = tuple(records)
        report = self._extraction_pipeline.run(
            record_tuple,
            self._admission_service.active_artifacts,
        )
        record_ids = tuple(record.record_id for record in record_tuple)
        checkpoints = [
            self._checkpoint_result(result, record_ids)
            for result in report.results
        ]
        if report.analysis is not None:
            checkpoints.extend(
                LifecycleCheckpoint(
                    status=CheckpointStatus.DEFERRED,
                    specification_id=None,
                    candidate_id=None,
                    artifact_id=None,
                    record_ids=deferral.record_ids or record_ids,
                    reasons=(_deferral_reason(deferral),),
                )
                for deferral in report.analysis.deferrals
            )
        if report.analyzer_error is not None:
            checkpoints.append(
                LifecycleCheckpoint(
                    status=CheckpointStatus.REJECTED,
                    specification_id=None,
                    candidate_id=None,
                    artifact_id=None,
                    record_ids=record_ids,
                    reasons=("extraction_error:" + report.analyzer_error,),
                )
            )
        return LifecycleRun(tuple(checkpoints))

    def _checkpoint_result(
        self,
        result: ArtifactCandidate | DeferredIntervention,
        record_ids: tuple[str, ...],
    ) -> LifecycleCheckpoint:
        if isinstance(result, DeferredIntervention):
            return LifecycleCheckpoint(
                status=CheckpointStatus.DEFERRED,
                specification_id=result.specification_id,
                candidate_id=None,
                artifact_id=None,
                record_ids=record_ids,
                reasons=(result.reason,),
            )
        try:
            contract_cases = tuple(self._case_builder.build_contract_cases(result))
            replay_cases = tuple(self._case_builder.build_replay_cases(result))
            decision = self._admission_service.evaluate(
                result,
                contract_cases,
                replay_cases,
            )
        except CaseConstructionError as error:
            # An artifact with no executable probe is refused on its own terms,
            # so the ledger must not read it as a harness malfunction.
            return self._error_checkpoint(
                result,
                record_ids,
                "case_construction_error:" + str(error),
            )
        except (KeyError, TypeError, ValueError) as error:
            return self._error_checkpoint(
                result,
                record_ids,
                "admission_setup_error:" + str(error),
            )
        except Exception as error:  # noqa: BLE001
            return self._error_checkpoint(
                result,
                record_ids,
                f"admission_error:{type(error).__name__}: {error}",
            )
        status = (
            CheckpointStatus.ACTIVATED
            if decision.accepted
            else CheckpointStatus.REJECTED
        )
        return LifecycleCheckpoint(
            status=status,
            specification_id=result.specification_id,
            candidate_id=result.candidate_id,
            artifact_id=result.artifact.artifact_id,
            record_ids=record_ids,
            reasons=decision.rejection_reasons,
            contract_case_ids=tuple(case.case_id for case in contract_cases),
            replay_case_ids=tuple(case.case_id for case in replay_cases),
            replayed_case_ids=(
                ()
                if decision.replay_report is None
                else decision.replay_report.case_ids
            ),
            contract_case_bindings=tuple(
                _contract_case_binding(case) for case in contract_cases
            ),
            replay_case_bindings=tuple(
                _replay_case_binding(case) for case in replay_cases
            ),
            snapshot_id=decision.snapshot.snapshot_id if decision.snapshot else None,
            bypassed_checks=decision.bypassed_checks,
            suppressed_reasons=decision.suppressed_reasons,
            policy_fingerprint=decision.policy_fingerprint,
            # A rejected revision is the main audit subject of this path: "v2 was
            # refused because it regressed a case v1 already answered" is only
            # readable if the lineage is recorded on the rejected checkpoint too.
            artifact_version=decision.artifact_version,
            predecessor_version=(
                None if decision.predecessor is None else decision.predecessor.version
            ),
            inherited_replay_case_ids=(
                ()
                if decision.predecessor is None
                else decision.predecessor.inherited_case_ids
            ),
        )

    @staticmethod
    def _error_checkpoint(
        result: ArtifactCandidate,
        record_ids: tuple[str, ...],
        reason: str,
    ) -> LifecycleCheckpoint:
        return LifecycleCheckpoint(
            status=CheckpointStatus.REJECTED,
            specification_id=result.specification_id,
            candidate_id=result.candidate_id,
            artifact_id=result.artifact.artifact_id,
            record_ids=record_ids,
            reasons=(reason,),
        )


def _deferral_reason(deferral: AnalysisDeferral) -> str:
    """Keep the refused cluster's identity in the reason the ledger stores."""

    if deferral.proposed_cluster_id:
        return f"analysis_deferred:{deferral.proposed_cluster_id}:{deferral.reason}"
    return "analysis_deferred:" + deferral.reason


def _contract_case_binding(case: ContractCase) -> dict[str, object]:
    return {
        "case_id": case.case_id,
        "category": case.category,
        "artifact_type": case.artifact_type.value,
        "payload": case.payload,
        "metadata": dict(case.metadata or {}),
    }


def _replay_case_binding(case: ReplayCase) -> dict[str, object]:
    """Reuse the snapshot's binding format, keyed for a flat ledger list."""

    return {"case_id": case.case_id, **replay_case_binding(case)}
