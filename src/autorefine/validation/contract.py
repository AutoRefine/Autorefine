"""Representation-specific executable contract checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from autorefine.artifacts.models import Artifact, ArtifactKind


@dataclass(frozen=True)
class ContractCase:
    case_id: str
    artifact_type: ArtifactKind
    category: str
    payload: Any
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class ContractRun:
    case_id: str
    passed: bool
    details: str = ""


class ContractRunner(Protocol):
    def run(self, artifact: Artifact, case: ContractCase) -> ContractRun:
        """Execute one standalone contract case."""


@dataclass(frozen=True)
class ContractDecision:
    accepted: bool
    runs: tuple[ContractRun, ...]
    rejection_reasons: tuple[str, ...]


class ContractGate:
    REQUIRED_CATEGORIES: ClassVar[Mapping[ArtifactKind, frozenset[str]]] = {
        ArtifactKind.RULE: frozenset({"positive_trigger", "negative_trigger"}),
        ArtifactKind.SKILL: frozenset({"completion", "recovery"}),
        ArtifactKind.SUBAGENT: frozenset({"success", "failure", "isolation"}),
    }

    def __init__(self, runner: ContractRunner) -> None:
        self._runner = runner

    def evaluate(
        self,
        artifact: Artifact,
        artifact_type: ArtifactKind,
        cases: Iterable[ContractCase],
    ) -> ContractDecision:
        case_tuple = tuple(cases)
        typed_cases = tuple(
            case for case in case_tuple if case.artifact_type is artifact_type
        )
        reasons: list[str] = []
        if not case_tuple:
            reasons.append("no_contract_cases")
        wrong_type = [
            case.case_id
            for case in case_tuple
            if case.artifact_type is not artifact_type
        ]
        if wrong_type:
            reasons.append("contract_case_type_mismatch")
        categories = {case.category for case in case_tuple}
        missing_categories = self.REQUIRED_CATEGORIES[artifact_type] - categories
        if missing_categories:
            reasons.append(
                "missing_contract_categories:" + ",".join(sorted(missing_categories))
            )
        runs = tuple(self._runner.run(artifact, case) for case in typed_cases)
        if any(run.case_id != case.case_id for run, case in zip(runs, typed_cases)):
            reasons.append("contract_case_id_mismatch")
        failed = [run.case_id for run in runs if not run.passed]
        if failed:
            reasons.append("contract_failures:" + ",".join(failed))
        return ContractDecision(
            accepted=not reasons,
            runs=runs,
            rejection_reasons=tuple(reasons),
        )
