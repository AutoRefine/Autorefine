"""Agent-facing tool schemas for artifact runtime operations."""

from collections.abc import Sequence
from typing import Any


def build_tool_schemas(
    skill_names: Sequence[str],
    subagent_names: Sequence[str],
) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = []
    if skill_names:
        schemas.extend(
            [
                _schema(
                    "load_skill",
                    "Load one applicable workflow.",
                    {
                        "name": {
                            "type": "string",
                            "enum": list(skill_names),
                        }
                    },
                    ["name"],
                ),
                _schema(
                    "complete_skill",
                    "Complete a loaded workflow with execution evidence.",
                    {
                        "name": {
                            "type": "string",
                            "enum": list(skill_names),
                        },
                        "outcome": {
                            "type": "string",
                            "enum": ["completed", "exhausted"],
                        },
                        "evidence": {"type": "string"},
                    },
                    ["name", "outcome", "evidence"],
                ),
            ]
        )
    if subagent_names:
        schemas.append(
            _schema(
                "ask_subagent",
                "Run one bounded delegated task.",
                {
                    "name": {
                        "type": "string",
                        "enum": list(subagent_names),
                    },
                    "input": {
                        "type": "object",
                        "description": ("Structured input for the selected subagent."),
                    },
                },
                ["name", "input"],
            )
        )
    return schemas


def _schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }
