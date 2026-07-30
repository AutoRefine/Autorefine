"""Runtime semantics for selected artifacts."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from .models import ArtifactBundle, SkillArtifact, SubagentArtifact
from .tool_schemas import build_tool_schemas

SubagentRunner = Callable[
    [SubagentArtifact, Mapping[str, Any]],
    Mapping[str, Any],
]


class ArtifactRuntime:
    LOAD_SKILL_TOOL = "load_skill"
    COMPLETE_SKILL_TOOL = "complete_skill"
    ASK_SUBAGENT_TOOL = "ask_subagent"

    def __init__(
        self,
        bundle: ArtifactBundle,
        subagent_runner: SubagentRunner,
    ) -> None:
        self._bundle = bundle
        self._skills = {item.name: item for item in bundle.skills}
        self._subagents = {item.name: item for item in bundle.subagents}
        self._subagent_runner = subagent_runner
        self.reset_run_state()

    @property
    def pending_skill_names(self) -> list[str]:
        return sorted(self._loaded_skills - set(self._completed_skills))

    def build_system_reminder(self) -> str:
        if not self._bundle.rules:
            return ""
        reminders = "\n".join(
            (
                f"- {escape(item.name)}: when "
                f"{escape(json.dumps(item.trigger, ensure_ascii=False))}, "
                f"{escape(item.response)} Verify by: {escape(item.verification)}"
            )
            for item in self._bundle.rules
        )
        return f"<artifact_rules>\n{reminders}\n</artifact_rules>"

    def build_catalog(self) -> str:
        skills = self._format_catalog(self._skills)
        subagents = self._format_catalog(self._subagents)
        return (
            f"<available_skills>\n{skills}\n</available_skills>\n\n"
            f"<available_subagents>\n{subagents}\n</available_subagents>"
        )

    def tool_schemas(self) -> list[dict[str, Any]]:
        return build_tool_schemas(
            tuple(self._skills),
            tuple(self._subagents),
        )

    def reset_run_state(self) -> None:
        self._loaded_skills: set[str] = set()
        self._completed_skills: dict[str, Mapping[str, str]] = {}
        self._skill_tool_observations: dict[str, set[str]] = {}
        self._subagent_calls = {name: 0 for name in self._subagents}

    def handles_tool(self, tool_name: str) -> bool:
        return tool_name in {
            self.LOAD_SKILL_TOOL,
            self.COMPLETE_SKILL_TOOL,
            self.ASK_SUBAGENT_TOOL,
        }

    def execute_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> str:
        if tool_name == self.LOAD_SKILL_TOOL:
            return self._load_skill(str(arguments.get("name", "")))
        if tool_name == self.COMPLETE_SKILL_TOOL:
            return self._complete_skill(
                str(arguments.get("name", "")),
                str(arguments.get("outcome", "")),
                str(arguments.get("evidence", "")),
            )
        if tool_name == self.ASK_SUBAGENT_TOOL:
            input_value = arguments.get("input")
            if not isinstance(input_value, Mapping):
                raise TypeError("Subagent input must be an object")
            return self._ask_subagent(
                str(arguments.get("name", "")),
                input_value,
            )
        raise ValueError(f"Artifact runtime does not handle tool: {tool_name}")

    def observe_parent_tool(self, tool_name: str) -> None:
        for skill_name in self.pending_skill_names:
            self._skill_tool_observations[skill_name].add(tool_name)

    def _load_skill(self, name: str) -> str:
        skill = self._require_skill(name)
        if name in self._loaded_skills:
            return f"<skill_already_loaded name={quoteattr(name)} />"
        self._loaded_skills.add(name)
        self._skill_tool_observations[name] = set()
        steps = "\n".join(
            f"{index}. {step}" for index, step in enumerate(skill.steps, 1)
        )
        return (
            f"<loaded_skill name={quoteattr(name)}>\n"
            f"Inputs: {escape(', '.join(skill.inputs))}\n"
            f"{escape(steps)}\n"
            f"Completion: {escape(skill.completion_contract)}\n"
            f"Recovery: {escape(skill.recovery)}\n"
            "</loaded_skill>"
        )

    def _complete_skill(
        self,
        name: str,
        outcome: str,
        evidence: str,
    ) -> str:
        skill = self._require_skill(name)
        if name not in self._loaded_skills:
            raise ValueError(f"Skill '{name}' must be loaded before completion")
        if name in self._completed_skills:
            return f"<skill_already_completed name={quoteattr(name)} />"
        if outcome not in {"completed", "exhausted"}:
            raise ValueError("Skill outcome must be completed or exhausted")
        if not evidence.strip():
            raise ValueError("Skill completion evidence must not be empty")
        observed = self._skill_tool_observations[name]
        missing_tools = set(skill.required_tools) - observed
        if missing_tools:
            raise ValueError(
                f"Skill '{name}' is missing required tools: "
                + ", ".join(sorted(missing_tools))
            )
        missing_groups = [
            group for group in skill.required_tool_groups if not set(group) & observed
        ]
        if missing_groups:
            raise ValueError(f"Skill '{name}' is missing required tool alternatives")
        self._completed_skills[name] = {
            "outcome": outcome,
            "evidence": evidence.strip(),
        }
        return (
            f"<completed_skill name={quoteattr(name)} "
            f"outcome={quoteattr(outcome)}>\n"
            f"{escape(evidence.strip())}\n"
            "</completed_skill>"
        )

    def _ask_subagent(
        self,
        name: str,
        input_value: Mapping[str, Any],
    ) -> str:
        subagent = self._subagents.get(name)
        if subagent is None:
            raise ValueError(f"Unknown subagent '{name}'")
        if self._subagent_calls[name] >= subagent.max_calls_per_run:
            raise ValueError(f"Subagent '{name}' call limit reached")
        _validate_schema(input_value, subagent.input_schema, "input")
        result = dict(self._subagent_runner(subagent, input_value))
        _validate_schema(result, subagent.output_schema, "output")
        self._subagent_calls[name] += 1
        return (
            f"<subagent_result name={quoteattr(name)}>\n"
            f"{escape(json.dumps(result, ensure_ascii=False))}\n"
            "</subagent_result>"
        )

    def _require_skill(self, name: str) -> SkillArtifact:
        skill = self._skills.get(name)
        if skill is None:
            raise ValueError(f"Unknown skill '{name}'")
        return skill

    @staticmethod
    def _format_catalog(artifacts: Mapping[str, Any]) -> str:
        if not artifacts:
            return "(none)"
        return "\n".join(
            f"- {escape(name)}\n  Trigger and capability: {escape(item.description)}"
            for name, item in artifacts.items()
        )


def _validate_schema(
    value: Mapping[str, Any],
    schema: Mapping[str, Any],
    label: str,
) -> None:
    if schema.get("type", "object") != "object":
        raise ValueError(f"Subagent {label} schema must describe an object")
    required = schema.get("required", ())
    missing = sorted(set(required) - set(value))
    if missing:
        raise ValueError(f"Subagent {label} is missing fields: " + ", ".join(missing))
    properties = schema.get("properties", {})
    if not isinstance(properties, Mapping):
        raise TypeError(f"Subagent {label} properties must be an object")
    if schema.get("additionalProperties") is False:
        extra = sorted(set(value) - set(properties))
        if extra:
            raise ValueError(
                f"Subagent {label} has unexpected fields: " + ", ".join(extra)
            )
    for name, field_value in value.items():
        field_schema = properties.get(name)
        if field_schema is None:
            continue
        _validate_field(field_value, field_schema, f"{label}.{name}")


def _validate_field(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
) -> None:
    expected_type = schema.get("type")
    type_checks = {
        "string": lambda item: isinstance(item, str),
        "number": lambda item: (
            isinstance(item, (int, float)) and not isinstance(item, bool)
        ),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "array": lambda item: isinstance(item, list),
        "object": lambda item: isinstance(item, Mapping),
        "null": lambda item: item is None,
    }
    if expected_type in type_checks and not type_checks[expected_type](value):
        raise TypeError(f"{path} must be {expected_type}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} is not an allowed value")
