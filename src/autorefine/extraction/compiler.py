"""Deterministic first-closure compilation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from typing import Any

from autorefine.artifacts.models import (
    Artifact,
    ArtifactProvenance,
    RuleArtifact,
    SkillArtifact,
    SubagentArtifact,
    artifact_kind,
)
from autorefine.artifacts.repository import (
    PredicateActivationMatcher,
    predicate_fields,
    unfalsifiable_predicates,
)
from autorefine.artifacts.runtime import ArtifactRuntime

from .generator import CandidateGenerator
from .models import (
    ArtifactCandidate,
    BoundaryCoverage,
    BoundaryProposal,
    ClosureCheck,
    ClosureDimension,
    ClosureReport,
    CompilationAttempt,
    CompilationResult,
    DeferredIntervention,
    InterventionSpecification,
)
from .policy import DEFAULT_COMPILATION_POLICY, CompilationPolicy

COMPILER_VERSION = "1"

MAX_SUBAGENT_CALLS_PER_RUN = 4

_TRIGGER_MATCHER = PredicateActivationMatcher()

_RUNTIME_TOOL_NAMES = frozenset(
    {
        ArtifactRuntime.LOAD_SKILL_TOOL,
        ArtifactRuntime.COMPLETE_SKILL_TOOL,
        ArtifactRuntime.ASK_SUBAGENT_TOOL,
    }
)


class BoundaryCompiler:
    """Select the first proposal that covers every declared requirement."""

    def __init__(
        self,
        candidate_generator: CandidateGenerator,
        policy: CompilationPolicy = DEFAULT_COMPILATION_POLICY,
    ) -> None:
        self._candidate_generator = candidate_generator
        self._policy = policy

    def compile(
        self,
        specification: InterventionSpecification,
    ) -> CompilationResult:
        order = self._policy.candidate_order(specification.declared_artifact_type)
        if not order:
            return DeferredIntervention(
                specification_id=specification.specification_id,
                attempts=(),
                reason="Direct type selection requires a declared artifact type",
            )
        attempts: list[CompilationAttempt] = []
        witnesses: list[str] = []
        for artifact_type in order:
            try:
                proposal = self._candidate_generator.generate(
                    specification,
                    artifact_type,
                    witnesses,
                )
                if proposal.artifact_type is not artifact_type:
                    raise ValueError("Generator returned a different artifact type")
                if artifact_kind(proposal.artifact) is not artifact_type:
                    raise ValueError(
                        "Generator returned an artifact with a different type"
                    )
                report = self._evaluate(specification, proposal)
            except (KeyError, TypeError, ValueError) as error:
                report = _invalid_proposal_report(str(error))
                proposal = None
            attempts.append(CompilationAttempt(artifact_type, report))
            # Without the closure test the first proposal wins outright; the
            # parse guard still stands so a malformed proposal never activates.
            if proposal is not None and (
                report.closed or not self._policy.enforce_closure
            ):
                return self._candidate(specification, proposal.artifact, attempts)
            witnesses.extend(report.witnesses)
        return DeferredIntervention(
            specification_id=specification.specification_id,
            attempts=tuple(attempts),
            reason="; ".join(witnesses) or "No boundary closed",
        )

    def _evaluate(
        self,
        specification: InterventionSpecification,
        proposal: BoundaryProposal,
    ) -> ClosureReport:
        if not self._policy.enforce_closure:
            return ClosureReport(())
        return ClosureReport(
            (
                *evaluate_closure(specification, proposal.coverage).checks,
                _structure_check(specification, proposal.artifact),
            )
        )

    def _candidate(
        self,
        specification: InterventionSpecification,
        artifact: Artifact,
        attempts: Sequence[CompilationAttempt],
    ) -> ArtifactCandidate:
        normalized_artifact = replace(
            artifact,
            activation=specification.activation,
            provenance=None,
        )
        candidate_id = _candidate_id(
            specification.specification_id,
            normalized_artifact,
        )
        return ArtifactCandidate(
            candidate_id=candidate_id,
            specification_id=specification.specification_id,
            artifact=replace(
                normalized_artifact,
                provenance=ArtifactProvenance(
                    candidate_id=candidate_id,
                    evidence_refs=tuple(sorted(specification.evidence_refs)),
                    compiler_version=COMPILER_VERSION,
                    policy_fingerprint=self._policy.fingerprint,
                ),
            ),
            attempts=tuple(attempts),
            correction_evidence=specification.correction_evidence,
            preservation_evidence=specification.preservation_evidence,
            revises=specification.revises,
        )


def evaluate_closure(
    specification: InterventionSpecification,
    coverage: BoundaryCoverage,
) -> ClosureReport:
    required_state = tuple(item.ref for item in specification.state_requirements)
    checks = (
        _set_check(
            ClosureDimension.OBSERVATION,
            specification.required_observations,
            coverage.observations,
            coverage,
            specification,
        ),
        _set_check(
            ClosureDimension.STATE,
            tuple(required_state),
            coverage.state_variables,
            coverage,
            specification,
        ),
        _set_check(
            ClosureDimension.DECISION,
            specification.dependent_decisions,
            coverage.decisions,
            coverage,
            specification,
        ),
        _completion_check(coverage, specification),
    )
    return ClosureReport(checks)


def _set_check(
    dimension: ClosureDimension,
    required: Sequence[str],
    covered: Sequence[str],
    coverage: BoundaryCoverage,
    specification: InterventionSpecification,
) -> ClosureCheck:
    missing = tuple(sorted(set(required) - set(covered)))
    invalid_evidence = _invalid_evidence(
        dimension,
        coverage,
        specification,
        evidence_required=bool(required),
    )
    return ClosureCheck(
        dimension=dimension,
        closed=not missing and not invalid_evidence,
        missing=missing,
        invalid_evidence=invalid_evidence,
    )


def _completion_check(
    coverage: BoundaryCoverage,
    specification: InterventionSpecification,
) -> ClosureCheck:
    missing = () if coverage.completion else (specification.completion_condition,)
    invalid_evidence = _invalid_evidence(
        ClosureDimension.COMPLETION,
        coverage,
        specification,
        evidence_required=True,
    )
    return ClosureCheck(
        dimension=ClosureDimension.COMPLETION,
        closed=not missing and not invalid_evidence,
        missing=missing,
        invalid_evidence=invalid_evidence,
    )


def _invalid_evidence(
    dimension: ClosureDimension,
    coverage: BoundaryCoverage,
    specification: InterventionSpecification,
    *,
    evidence_required: bool,
) -> tuple[str, ...]:
    references = coverage.evidence.get(dimension, ())
    invalid = tuple(sorted(set(references) - specification.evidence_refs))
    if evidence_required and not references:
        return ("missing evidence",)
    if evidence_required and not (
        set(references) & set(specification.correction_evidence)
    ):
        return (*invalid, "missing correction evidence")
    field_evidence = specification.evidence_for(
        {
            ClosureDimension.OBSERVATION: "required_observations",
            ClosureDimension.STATE: "state_requirements",
            ClosureDimension.DECISION: "dependent_decisions",
            ClosureDimension.COMPLETION: "completion_condition",
        }[dimension]
    )
    if evidence_required and not (set(references) & set(field_evidence)):
        return (*invalid, "missing field-linked evidence")
    return invalid


def _structure_check(
    specification: InterventionSpecification,
    artifact: Artifact,
) -> ClosureCheck:
    missing: list[str] = []
    if isinstance(artifact, RuleArtifact):
        if specification.state_requirements:
            missing.append("rule cannot own declared state")
        if (
            not artifact.trigger
            or not artifact.response.strip()
            or not artifact.verification.strip()
        ):
            missing.append("rule requires trigger, response, and verification")
        missing.extend(_rule_trigger_missing(specification, artifact.trigger))
    elif isinstance(artifact, SkillArtifact):
        missing_state = sorted(
            {item.ref for item in specification.state_requirements}
            - set(artifact.inputs)
        )
        if missing_state:
            missing.extend(f"skill state ownership: {item}" for item in missing_state)
        if (
            not artifact.steps
            or not artifact.completion_contract.strip()
            or not artifact.recovery.strip()
        ):
            missing.append("skill requires steps, completion contract, and recovery")
        reserved = sorted(_skill_tools(artifact) & _RUNTIME_TOOL_NAMES)
        if reserved:
            missing.append(
                "skill cannot require artifact runtime tools: " + ", ".join(reserved)
            )
    elif isinstance(artifact, SubagentArtifact):
        if not artifact.isolated_context:
            missing.append("subagent must use isolated context")
        if not artifact.input_schema or not artifact.output_schema:
            missing.append("subagent requires input and output schemas")
        if artifact.input_schema.get("additionalProperties") is not False:
            missing.append("subagent input schema must reject undeclared fields")
        missing.extend(_subagent_return_missing(artifact.output_schema))
        if artifact.max_calls_per_run > MAX_SUBAGENT_CALLS_PER_RUN:
            missing.append(
                "subagent loop must be bounded to at most "
                f"{MAX_SUBAGENT_CALLS_PER_RUN} calls per run"
            )
        if (
            not artifact.success_condition.strip()
            or not artifact.failure_condition.strip()
            or not artifact.summary_contract.strip()
        ):
            missing.append("subagent requires success, failure, and summary contracts")
    else:
        missing.append("unsupported artifact type")
    return ClosureCheck(
        dimension=ClosureDimension.STRUCTURE,
        closed=not missing,
        missing=tuple(missing),
    )


def _rule_trigger_missing(
    specification: InterventionSpecification,
    trigger: Mapping[str, Any],
) -> tuple[str, ...]:
    if not trigger:
        return ()
    if "always" in trigger:
        return ("rule trigger must be falsifiable rather than always active",)
    try:
        fields = predicate_fields(trigger)
        # A field the probe omits short-circuits the matcher before it resolves
        # the predicate's operation, so unknown operations would escape here.
        _TRIGGER_MATCHER.matches(trigger, dict.fromkeys(fields))
    except (KeyError, TypeError, ValueError) as error:
        return (f"rule trigger is not an evaluable predicate: {error}",)
    if not fields:
        return ("rule trigger must read at least one required observation",)
    unfalsifiable = tuple(
        f"rule trigger predicate admits no counterfactual: {item}"
        for item in unfalsifiable_predicates(trigger)
    )
    undeclared = tuple(
        f"rule trigger reads undeclared observation: {item}"
        for item in sorted(fields - set(specification.required_observations))
    )
    return unfalsifiable + undeclared


def _skill_tools(artifact: SkillArtifact) -> set[str]:
    declared = set(artifact.required_tools)
    for group in artifact.required_tool_groups:
        declared.update(group)
    return declared


def _subagent_return_missing(output_schema: Mapping[str, Any]) -> tuple[str, ...]:
    """Require a return contract that can distinguish the two terminations."""

    if not output_schema:
        return ()
    missing: list[str] = []
    required = output_schema.get("required") or ()
    if not isinstance(required, (list, tuple)) or not required:
        missing.append("subagent output schema must declare required return fields")
        return tuple(missing)
    properties = output_schema.get("properties") or {}
    if not isinstance(properties, Mapping):
        return ("subagent output schema properties must be an object",)
    if not any(_declares_termination(properties.get(str(name))) for name in required):
        missing.append(
            "subagent output schema must declare a required status field that "
            "separates success from failure termination"
        )
    return tuple(missing)


def _declares_termination(field_schema: Any) -> bool:
    """Accept any required field whose domain has at least two terminations."""

    if not isinstance(field_schema, Mapping):
        return False
    if str(field_schema.get("type", "")) == "boolean":
        return True
    enumerated = field_schema.get("enum")
    if not isinstance(enumerated, (list, tuple)):
        return False
    return len({str(item) for item in enumerated}) >= 2


def _invalid_proposal_report(message: str) -> ClosureReport:
    return ClosureReport(
        tuple(
            ClosureCheck(
                dimension=dimension,
                closed=False,
                missing=(message,),
            )
            for dimension in ClosureDimension
        )
    )


def _candidate_id(specification_id: str, artifact: Artifact) -> str:
    payload = {
        "specification_id": specification_id,
        "artifact": asdict(artifact),
    }
    source = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(source.encode()).hexdigest()[:16]
