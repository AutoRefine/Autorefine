"""Representation-specific contract probes that precede end-task evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

from autorefine.artifacts import (
    Artifact,
    ArtifactBundle,
    ArtifactKind,
    ArtifactRuntime,
    PredicateActivationMatcher,
    RuleArtifact,
    SkillArtifact,
    SubagentArtifact,
    artifact_kind,
    unfalsifiable_predicates,
)

from .contract import ContractCase, ContractGate, ContractRun

SENTINEL = "__autorefine_absent__"

_MATCHER = PredicateActivationMatcher()


class ContractViolation(Exception):
    """A probe outcome that contradicts the artifact's declared boundary."""


@dataclass(frozen=True)
class RuleProbe:
    observation: Mapping[str, Any]

    @classmethod
    def from_payload(cls, payload: Any) -> RuleProbe:
        return cls(observation=_probe_mapping(payload, "observation"))


@dataclass(frozen=True)
class SkillProbe:
    available_tools: frozenset[str]

    @classmethod
    def from_payload(cls, payload: Any) -> SkillProbe:
        return cls(available_tools=_probe_names(payload, "available_tools"))


@dataclass(frozen=True)
class SubagentProbe:
    declared_input: Mapping[str, Any]
    success_output: Mapping[str, Any]
    failure_output: Mapping[str, Any]
    undeclared_state: Mapping[str, Any]

    @classmethod
    def from_payload(cls, payload: Any) -> SubagentProbe:
        return cls(
            declared_input=_probe_mapping(payload, "input"),
            success_output=_probe_mapping(payload, "success_output"),
            failure_output=_probe_mapping(payload, "failure_output"),
            undeclared_state=_probe_mapping(payload, "undeclared_state"),
        )


class ArtifactContractRunner:
    """Test one artifact against its own boundary without running a task.

    Skills are exercised inside a runtime that carries only the artifact and
    the parent's tool names. The procedure must reach an observable completion
    there and must not reach it once a declared tool is withheld.
    """

    def __init__(self) -> None:
        self._handlers: Mapping[
            tuple[ArtifactKind, str],
            Callable[[Any, Any], str],
        ] = {
            (ArtifactKind.RULE, "positive_trigger"): self._rule_positive_trigger,
            (ArtifactKind.RULE, "negative_trigger"): self._rule_negative_trigger,
            (ArtifactKind.SKILL, "completion"): self._skill_completion,
            (ArtifactKind.SKILL, "recovery"): self._skill_recovery,
            (ArtifactKind.SUBAGENT, "success"): self._subagent_success,
            (ArtifactKind.SUBAGENT, "failure"): self._subagent_failure,
            (ArtifactKind.SUBAGENT, "isolation"): self._subagent_isolation,
        }
        declared = {
            (artifact_type, category)
            for artifact_type, categories in ContractGate.REQUIRED_CATEGORIES.items()
            for category in categories
        }
        if set(self._handlers) != declared:
            raise ValueError(
                "Contract handlers must mirror ContractGate.REQUIRED_CATEGORIES"
            )

    def run(self, artifact: Artifact, case: ContractCase) -> ContractRun:
        try:
            artifact_type = artifact_kind(artifact)
            if artifact_type is not case.artifact_type:
                raise ContractViolation(
                    f"contract case requires a {case.artifact_type.value} artifact, "
                    f"got {artifact_type.value}"
                )
            handler = self._handlers.get((artifact_type, case.category))
            if handler is None:
                raise ContractViolation(
                    f"unsupported contract category: {case.category}"
                )
            details = handler(artifact, case.payload)
        except Exception as error:  # noqa: BLE001
            return ContractRun(
                case.case_id,
                passed=False,
                details=f"{type(error).__name__}: {error}",
            )
        return ContractRun(case.case_id, passed=True, details=details)

    def _rule_positive_trigger(self, artifact: RuleArtifact, payload: Any) -> str:
        probe = RuleProbe.from_payload(payload)
        matched, reasons = _MATCHER.matches(artifact.trigger, probe.observation)
        if not matched:
            raise ContractViolation(
                "trigger did not fire on the positive probe: " + _reasons(reasons)
            )
        return "trigger_fired:" + _reasons(reasons)

    def _rule_negative_trigger(self, artifact: RuleArtifact, payload: Any) -> str:
        probe = RuleProbe.from_payload(payload)
        matched, reasons = _MATCHER.matches(artifact.trigger, probe.observation)
        if matched:
            raise ContractViolation(
                "trigger fired on the negative probe: " + _reasons(reasons)
            )
        return "trigger_withheld:" + _reasons(reasons)

    def _skill_completion(self, artifact: SkillArtifact, payload: Any) -> str:
        probe = SkillProbe.from_payload(payload)
        unavailable = _unavailable_requirements(artifact, probe.available_tools)
        if unavailable:
            raise ContractViolation(
                "skill requires tools the parent does not expose: "
                + ", ".join(unavailable)
            )
        _execute_skill(
            artifact,
            _sufficient_tools(artifact),
            outcome="completed",
            evidence=artifact.completion_contract,
        )
        withheld = _withheld_tool_requirement(artifact)
        if withheld is None:
            return "completion_reached_without_tool_requirements"
        label, observed = withheld
        try:
            _execute_skill(
                artifact,
                observed,
                outcome="completed",
                evidence=artifact.completion_contract,
            )
        except ValueError:
            return f"completion_requires:{label}"
        raise ContractViolation(f"skill completed without its declared tool {label}")

    def _skill_recovery(self, artifact: SkillArtifact, payload: Any) -> str:
        """Require an exhausted run to terminate with declared recovery evidence.

        This probe only rejects a skill whose recovery is silent; it cannot
        judge whether the recovery text is the right one for the failure.
        """

        SkillProbe.from_payload(payload)
        _execute_skill(
            artifact,
            _sufficient_tools(artifact),
            outcome="exhausted",
            evidence=artifact.recovery,
        )
        return "recovery_terminated_observably"

    def _subagent_success(self, artifact: SubagentArtifact, payload: Any) -> str:
        probe = SubagentProbe.from_payload(payload)
        _invoke_subagent(artifact, probe.declared_input, probe.success_output)
        return "success_return_conforms:" + _reject_incomplete_return(
            artifact,
            probe.declared_input,
            probe.success_output,
        )

    def _subagent_failure(self, artifact: SubagentArtifact, payload: Any) -> str:
        probe = SubagentProbe.from_payload(payload)
        _invoke_subagent(artifact, probe.declared_input, probe.failure_output)
        return "failure_return_conforms:" + _reject_incomplete_return(
            artifact,
            probe.declared_input,
            probe.failure_output,
        )

    def _subagent_isolation(self, artifact: SubagentArtifact, payload: Any) -> str:
        probe = SubagentProbe.from_payload(payload)
        if not artifact.isolated_context:
            raise ContractViolation("subagent does not declare an isolated context")
        if not probe.undeclared_state:
            raise ContractViolation("isolation probe requires undeclared parent state")
        declared_fields = set(artifact.input_schema.get("properties", {}))
        overlap = sorted(set(probe.undeclared_state) & declared_fields)
        if overlap:
            raise ContractViolation(
                "isolation probe must use fields the input schema omits: "
                + ", ".join(overlap)
            )
        _expect_refusal(
            lambda: _invoke_subagent(
                artifact,
                {**probe.declared_input, **probe.undeclared_state},
                probe.success_output,
            ),
            "subagent accepted undeclared parent state",
        )
        _invoke_subagent(artifact, probe.declared_input, probe.success_output)
        return "isolation_enforced"


def build_schema_probe(
    schema: Mapping[str, Any],
    *,
    alternate: bool = False,
) -> dict[str, Any]:
    """Build the smallest object satisfying a schema's declared required fields.

    Only the first schema level is populated; nested object and array item
    schemas are left at their empty value. ``alternate`` selects the last
    member of an enumerated field and inverts a boolean, so a schema that
    declares its termination status either way yields a distinguishable failure
    probe.
    """

    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise TypeError("Schema properties must be an object")
    required = schema.get("required", ())
    if not isinstance(required, (list, tuple)):
        raise TypeError("Schema required must be a sequence")
    return {
        str(name): _example_value(properties.get(str(name), {}), alternate=alternate)
        for name in required
    }


def build_positive_observation(trigger: Mapping[str, Any]) -> dict[str, Any]:
    """Build the smallest observation on which a trigger's guard must fire.

    A ``not`` clause is satisfied by leaving its field out, because the matcher
    reads an absent field as a failed predicate. The result is evaluated before
    it is returned, so a trigger whose clauses cannot hold together is reported
    here instead of surfacing as a probe failure later.
    """

    observation: dict[str, Any] = {}
    for predicate in _positive_predicates(trigger):
        _apply_predicate(predicate, observation, satisfy=True)
    matched, reasons = _MATCHER.matches(trigger, observation)
    if not matched:
        raise ValueError(
            "trigger has no satisfying observation: " + _reasons(reasons)
        )
    return observation


def _positive_predicates(trigger: Mapping[str, Any]) -> tuple[Any, ...]:
    """Collect the predicates that must hold for the whole trigger to fire."""

    predicates: list[Any] = []
    for mode in ("all", "any"):
        declared = trigger.get(mode)
        if declared is None:
            continue
        if not isinstance(declared, (list, tuple)):
            raise TypeError(f"Trigger {mode} must be a list")
        if not declared:
            raise ValueError(f"Trigger {mode} must not be empty")
        # One satisfied member is enough for "any"; "all" needs every member.
        predicates.extend(declared if mode == "all" else declared[:1])
    if not predicates and trigger.get("not") is None:
        raise ValueError("Trigger must use all, any, or not to admit a probe")
    return tuple(predicates)


def sufficient_tools(artifact: SkillArtifact) -> frozenset[str]:
    """Return the tool names a parent must expose for a skill to complete."""

    return _sufficient_tools(artifact)


def build_negative_observation(
    trigger: Mapping[str, Any],
    observation: Mapping[str, Any],
) -> dict[str, Any]:
    """Perturb only the fields a trigger reads so its guard must withhold.

    Each attempt falsifies the smallest group that can make the trigger
    withhold, and the result is evaluated against the matcher before it is
    returned. A probe therefore never claims to be negative while the trigger
    still fires.
    """

    unfalsifiable = unfalsifiable_predicates(trigger)
    if unfalsifiable:
        raise ValueError(
            "trigger has no minimal counterfactual: " + "; ".join(unfalsifiable)
        )
    matched, reasons = _MATCHER.matches(trigger, observation)
    if not matched:
        raise ValueError(
            "negative probe requires a firing baseline observation: "
            + _reasons(reasons)
        )
    failures: list[str] = []
    for label, build in _negative_attempts(trigger, observation):
        try:
            candidate = build()
            matched, _ = _MATCHER.matches(trigger, candidate)
        except (TypeError, ValueError) as error:
            failures.append(f"{label}: {error}")
            continue
        if not matched:
            return candidate
        failures.append(f"{label}: trigger still fired")
    raise ValueError(
        "trigger has no minimal counterfactual: " + "; ".join(failures)
    )


def _negative_attempts(
    trigger: Mapping[str, Any],
    observation: Mapping[str, Any],
) -> tuple[tuple[str, Callable[[], dict[str, Any]]], ...]:
    attempts: list[tuple[str, Callable[[], dict[str, Any]]]] = []
    for mode in ("all", "any"):
        predicates = trigger.get(mode)
        if predicates is None:
            continue
        if not isinstance(predicates, (list, tuple)):
            raise TypeError(f"Trigger {mode} must be a list")
        if mode == "all":
            attempts.extend(
                (
                    f"all[{index}]",
                    partial(_perturbed, observation, (predicate,), satisfy=False),
                )
                for index, predicate in enumerate(predicates)
            )
        else:
            attempts.append(
                (
                    "any",
                    partial(
                        _perturbed,
                        observation,
                        tuple(predicates),
                        satisfy=False,
                    ),
                )
            )
    negated = trigger.get("not")
    if negated is not None:
        attempts.append(
            ("not", partial(_perturbed, observation, (negated,), satisfy=True))
        )
    if not attempts:
        raise ValueError("Trigger must use all, any, or not to be falsifiable")
    return tuple(attempts)


def _perturbed(
    observation: Mapping[str, Any],
    predicates: Sequence[Any],
    *,
    satisfy: bool,
) -> dict[str, Any]:
    negative = dict(observation)
    for predicate in predicates:
        _apply_predicate(predicate, negative, satisfy=satisfy)
    return negative


def _apply_predicate(
    predicate: Any,
    target: dict[str, Any],
    *,
    satisfy: bool,
) -> None:
    if not isinstance(predicate, Mapping):
        raise TypeError("Trigger predicates must be mappings")
    field_name = str(predicate.get("field", ""))
    if not field_name:
        raise ValueError("Trigger predicates require a field")
    operation = str(predicate.get("op", "eq"))
    expected = predicate.get("value")
    target[field_name] = (
        _satisfying_value(operation, expected)
        if satisfy
        else _falsifying_value(operation, expected)
    )


def _falsifying_value(operation: str, expected: Any) -> Any:
    values = {
        "eq": lambda: _other_value(expected),
        "ne": lambda: expected,
        "gt": lambda: _shifted(expected, -1),
        "gte": lambda: _shifted(expected, -1),
        "lt": lambda: _shifted(expected, 1),
        "lte": lambda: _shifted(expected, 1),
        "in": lambda: _absent_member(expected),
        "contains": lambda: _empty_container(expected),
    }
    return _resolve_operation(values, operation)


def _satisfying_value(operation: str, expected: Any) -> Any:
    values = {
        "eq": lambda: expected,
        "ne": lambda: _other_value(expected),
        "gt": lambda: _shifted(expected, 1),
        "gte": lambda: expected,
        "lt": lambda: _shifted(expected, -1),
        "lte": lambda: expected,
        "in": lambda: _first_member(expected),
        "contains": lambda: [expected],
    }
    return _resolve_operation(values, operation)


def _resolve_operation(
    values: Mapping[str, Callable[[], Any]],
    operation: str,
) -> Any:
    if operation not in values:
        raise ValueError(f"Unknown trigger operation: {operation}")
    return values[operation]()


def _other_value(expected: Any) -> Any:
    if isinstance(expected, bool):
        return not expected
    if isinstance(expected, (int, float)):
        return expected + 1
    return SENTINEL if expected != SENTINEL else ""


def _shifted(expected: Any, delta: int) -> Any:
    if isinstance(expected, bool) or not isinstance(expected, (int, float)):
        raise TypeError(
            "Trigger ordering operations require a numeric value, got "
            f"{type(expected).__name__}"
        )
    return expected + delta


def _absent_member(expected: Any) -> Any:
    """Return a value the ``in`` collection cannot contain."""

    if isinstance(expected, str):
        return expected + SENTINEL
    if not isinstance(expected, (list, tuple)):
        raise TypeError("Trigger in operation requires a collection value")
    candidate = SENTINEL
    while candidate in expected:
        candidate += "_"
    return candidate


def _empty_container(expected: Any) -> Any:
    """Return a value that cannot contain the ``contains`` operand."""

    if isinstance(expected, str) and not expected:
        raise ValueError("Trigger contains operation requires a non-empty value")
    return []


def _first_member(expected: Any) -> Any:
    if not isinstance(expected, (list, tuple, str)) or not expected:
        raise ValueError("Trigger in operation requires a non-empty collection")
    return expected[0]


def _example_value(field_schema: Any, *, alternate: bool = False) -> Any:
    if not isinstance(field_schema, Mapping):
        raise TypeError("Schema field definitions must be objects")
    enumerated = field_schema.get("enum")
    if isinstance(enumerated, (list, tuple)) and enumerated:
        return enumerated[-1] if alternate else enumerated[0]
    if str(field_schema.get("type", "")) == "boolean":
        return alternate
    examples: Mapping[str, Any] = {
        "string": "probe",
        "integer": 0,
        "number": 0,
        "boolean": False,
        "array": [],
        "object": {},
        "null": None,
    }
    return examples.get(str(field_schema.get("type", "string")), "probe")


def _unavailable_requirements(
    artifact: SkillArtifact,
    available: frozenset[str],
) -> tuple[str, ...]:
    """Report requirements the parent cannot satisfy.

    A plain required tool must be present. A required tool group is satisfied by
    any one of its members, so it only counts as unavailable when the parent
    exposes none of them.
    """

    unavailable = sorted(set(artifact.required_tools) - available)
    for group in artifact.required_tool_groups:
        if group and not (set(group) & available):
            unavailable.append("|".join(sorted(group)))
    return tuple(unavailable)


def _sufficient_tools(artifact: SkillArtifact) -> frozenset[str]:
    alternatives = {group[0] for group in artifact.required_tool_groups if group}
    return frozenset(set(artifact.required_tools) | alternatives)


def _withheld_tool_requirement(
    artifact: SkillArtifact,
) -> tuple[str, frozenset[str]] | None:
    sufficient = _sufficient_tools(artifact)
    if artifact.required_tools:
        withheld = min(artifact.required_tools)
        return withheld, sufficient - {withheld}
    for group in artifact.required_tool_groups:
        if group:
            return "|".join(sorted(group)), sufficient - set(group)
    return None


def _execute_skill(
    artifact: SkillArtifact,
    observed_tools: frozenset[str],
    *,
    outcome: str,
    evidence: str,
) -> None:
    runtime = ArtifactRuntime(
        ArtifactBundle(skills=(artifact,)),
        _refuse_subagent,
    )
    runtime.execute_tool(
        ArtifactRuntime.LOAD_SKILL_TOOL,
        {"name": artifact.name},
    )
    for tool_name in sorted(observed_tools):
        runtime.observe_parent_tool(tool_name)
    runtime.execute_tool(
        ArtifactRuntime.COMPLETE_SKILL_TOOL,
        {"name": artifact.name, "outcome": outcome, "evidence": evidence},
    )
    if runtime.pending_skill_names:
        raise ContractViolation(
            "skill did not reach an observable completion inside the parent context"
        )


def _invoke_subagent(
    artifact: SubagentArtifact,
    declared_input: Mapping[str, Any],
    output: Mapping[str, Any],
) -> Mapping[str, Any]:
    received: list[Mapping[str, Any]] = []

    def runner(
        _subagent: SubagentArtifact,
        value: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        received.append(dict(value))
        return output

    runtime = ArtifactRuntime(ArtifactBundle(subagents=(artifact,)), runner)
    runtime.execute_tool(
        ArtifactRuntime.ASK_SUBAGENT_TOOL,
        {"name": artifact.name, "input": dict(declared_input)},
    )
    if len(received) != 1:
        raise ContractViolation("subagent was not invoked exactly once")
    if received[0] != dict(declared_input):
        raise ContractViolation(
            "subagent received an input the parent did not declare: "
            f"{sorted(received[0])} instead of {sorted(declared_input)}"
        )
    return received[0]


def _reject_incomplete_return(
    artifact: SubagentArtifact,
    declared_input: Mapping[str, Any],
    output: Mapping[str, Any],
) -> str:
    required = artifact.output_schema.get("required", ())
    dropped = next((name for name in required if name in output), None)
    if dropped is None:
        return "no_required_return_fields"
    incomplete = {
        name: value for name, value in output.items() if name != dropped
    }
    _expect_refusal(
        lambda: _invoke_subagent(artifact, declared_input, incomplete),
        f"subagent accepted a return missing {dropped}",
    )
    return f"enforced:{dropped}"


def _expect_refusal(probe: Callable[[], Any], message: str) -> None:
    try:
        probe()
    except (KeyError, TypeError, ValueError):
        return
    raise ContractViolation(message)


def _refuse_subagent(
    _subagent: SubagentArtifact,
    _input: Mapping[str, Any],
) -> Mapping[str, Any]:
    raise ContractViolation("a skill contract probe must not delegate to a subagent")


def _probe_mapping(payload: Any, key: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError("Contract probes must be objects")
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"Contract probe requires an object for {key!r}")
    return dict(value)


def _probe_names(payload: Any, key: str) -> frozenset[str]:
    if not isinstance(payload, Mapping):
        raise TypeError("Contract probes must be objects")
    value = payload.get(key)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"Contract probe requires a sequence for {key!r}")
    return frozenset(str(item) for item in value)


def _reasons(reasons: Sequence[str]) -> str:
    return ",".join(str(item) for item in reasons)
