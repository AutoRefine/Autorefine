"""Paired active-versus-staged replay evaluation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from autorefine.artifacts.models import ArtifactBundle

from .policy import AdmissionPolicy


class ReplayRole(str, Enum):
    CORRECTION = "correction"
    PRESERVATION = "preservation"


@dataclass(frozen=True)
class ReplayCase:
    case_id: str
    role: ReplayRole
    payload: Any
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        references = tuple(self.evidence_refs)
        if any(not isinstance(reference, str) for reference in references):
            raise TypeError("Replay evidence references must be strings")
        object.__setattr__(self, "evidence_refs", references)


@dataclass(frozen=True)
class ReplayRun:
    case_id: str
    score: float
    error: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.score, (int, float))
            or isinstance(self.score, bool)
            or not math.isfinite(self.score)
            or not 0.0 <= self.score <= 1.0
        ):
            raise ValueError("Replay score must be between zero and one")


def replay_case_binding(case: ReplayCase) -> dict[str, Any]:
    """Serialize one case so a later revision can be re-tested on it.

    This is the inverse of :func:`replay_case_from_binding`, and the pair has to
    round-trip exactly: an inherited case is written back into the snapshot it
    was read from, so any drift would move the snapshot's content-addressed ID.
    """

    return {
        "role": case.role.value,
        "payload": case.payload,
        "evidence_refs": list(case.evidence_refs),
    }


def replay_case_from_binding(
    case_id: str,
    binding: Mapping[str, Any],
) -> ReplayCase:
    role = str(binding["role"])
    if role not in {item.value for item in ReplayRole}:
        raise ValueError(f"Replay case {case_id} has an unknown role: {role}")
    return ReplayCase(
        case_id=case_id,
        role=ReplayRole(role),
        payload=binding["payload"],
        evidence_refs=tuple(str(item) for item in binding["evidence_refs"]),
    )


class ReplayRunner(Protocol):
    def run(
        self,
        case: ReplayCase,
        artifact_bundle: ArtifactBundle,
    ) -> ReplayRun:
        """Execute and evaluate one repository snapshot."""


@dataclass(frozen=True)
class ReplayComparison:
    case_id: str
    role: ReplayRole
    active_score: float
    staged_score: float
    active_error: str | None = None
    staged_error: str | None = None

    @property
    def delta(self) -> float:
        return self.staged_score - self.active_score


@dataclass(frozen=True)
class ReplayReport:
    comparisons: tuple[ReplayComparison, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "comparisons", tuple(self.comparisons))

    @property
    def case_ids(self) -> tuple[str, ...]:
        return tuple(item.case_id for item in self.comparisons)


class ReplaySuite:
    def __init__(self, runner: ReplayRunner) -> None:
        self._runner = runner

    def run(
        self,
        cases: Iterable[ReplayCase],
        active_bundle: ArtifactBundle,
        staged_bundle: ArtifactBundle,
    ) -> ReplayReport:
        comparisons = []
        seen: set[str] = set()
        for case in cases:
            if case.case_id in seen:
                raise ValueError(f"Duplicate replay case: {case.case_id}")
            seen.add(case.case_id)
            active = self._runner.run(case, active_bundle)
            staged = self._runner.run(case, staged_bundle)
            if active.case_id != case.case_id or staged.case_id != case.case_id:
                raise ValueError("Replay runner returned a different case ID")
            comparisons.append(
                ReplayComparison(
                    case_id=case.case_id,
                    role=case.role,
                    active_score=active.score,
                    staged_score=staged.score,
                    active_error=active.error,
                    staged_error=staged.error,
                )
            )
        return ReplayReport(tuple(comparisons))


@dataclass(frozen=True)
class ReplayDecision:
    accepted: bool
    correction_delta: float
    regressed_preservation_cases: tuple[str, ...]
    rejection_reasons: tuple[str, ...]
    regressed_correction_cases: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReplayGate:
    """Decide paper Eq.(4) over one paired replay report.

    ``tolerance`` is a per-case slack on score noise, so it tightens the
    correction sum and loosens the preservation floor by the same amount.
    Rejecting any regressed correction case is deliberately stricter than
    Eq.(4), which only constrains the correction sum.
    """

    tolerance: float = 0.0
    require_preservation: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.tolerance, (int, float))
            or isinstance(self.tolerance, bool)
            or not math.isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError("Replay tolerance must be a finite non-negative number")

    @classmethod
    def from_policy(cls, policy: AdmissionPolicy) -> ReplayGate:
        return cls(require_preservation=policy.require_preservation)

    def evaluate(self, report: ReplayReport) -> ReplayDecision:
        corrections = tuple(
            item for item in report.comparisons if item.role is ReplayRole.CORRECTION
        )
        preservation = tuple(
            item for item in report.comparisons if item.role is ReplayRole.PRESERVATION
        )
        correction_delta = sum(item.delta for item in corrections)
        regressed_corrections = tuple(
            item.case_id for item in corrections if item.delta < -self.tolerance
        )
        regressed_preservation = tuple(
            item.case_id for item in preservation if item.delta < -self.tolerance
        )
        staged_errors = tuple(
            item.case_id for item in report.comparisons if item.staged_error is not None
        )
        active_errors = tuple(
            item.case_id for item in report.comparisons if item.active_error is not None
        )
        reasons = []
        if not corrections:
            reasons.append("no_correction_cases")
        elif correction_delta <= self.tolerance:
            reasons.append("no_correction_improvement")
        if not preservation and self.require_preservation:
            reasons.append("no_preservation_cases")
        if regressed_corrections:
            reasons.append(_reason("correction_regression", regressed_corrections))
        if regressed_preservation and self.require_preservation:
            reasons.append(_reason("preservation_regression", regressed_preservation))
        if staged_errors:
            reasons.append(_reason("staged_execution_error", staged_errors))
        if active_errors:
            reasons.append(_reason("active_execution_error", active_errors))
        return ReplayDecision(
            accepted=not reasons,
            correction_delta=correction_delta,
            regressed_correction_cases=regressed_corrections,
            regressed_preservation_cases=regressed_preservation,
            rejection_reasons=tuple(reasons),
        )


def _reason(code: str, case_ids: tuple[str, ...]) -> str:
    """Name the offending cases, so a ledger entry stays diagnosable.

    Without the IDs, a candidate that regressed one case and one that could not
    be executed at all leave the same trace.
    """

    return f"{code}:" + ",".join(sorted(case_ids))
