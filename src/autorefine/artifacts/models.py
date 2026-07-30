"""Serializable contracts for reusable agent artifacts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, TypeAlias


class _FrozenDict(dict[Any, Any]):
    """A JSON-serializable mapping that rejects in-place mutation."""

    def __copy__(self) -> _FrozenDict:
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> _FrozenDict:
        return self

    def _immutable(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("Frozen mapping cannot be mutated")

    __delitem__ = _immutable
    __ior__ = _immutable
    __setitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable


class _FrozenList(list[Any]):
    """A JSON-serializable list that rejects in-place mutation."""

    def __copy__(self) -> _FrozenList:
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> _FrozenList:
        return self

    def _immutable(self, *_args: Any, **_kwargs: Any) -> None:
        raise TypeError("Frozen list cannot be mutated")

    __delitem__ = _immutable
    __iadd__ = _immutable
    __imul__ = _immutable
    __setitem__ = _immutable
    append = _immutable
    clear = _immutable
    extend = _immutable
    insert = _immutable
    pop = _immutable
    remove = _immutable
    reverse = _immutable
    sort = _immutable


def freeze_json_value(value: Any) -> Any:
    """Validate and recursively copy a JSON-like value into frozen containers."""

    if isinstance(value, Mapping):
        invalid_keys = tuple(key for key in value if not isinstance(key, str))
        if invalid_keys:
            raise TypeError("JSON-like mapping keys must be strings")
        return _FrozenDict(
            (key, freeze_json_value(item)) for key, item in value.items()
        )
    if isinstance(value, list):
        return _FrozenList(freeze_json_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(freeze_json_value(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError(
        f"Unsupported JSON-like value type: {type(value).__name__}"
    )


def _string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{field_name} must be a sequence of strings")
    if any(not isinstance(item, str) for item in value):
        raise TypeError(f"{field_name} entries must be strings")
    return tuple(value)


class ArtifactKind(str, Enum):
    RULE = "rule"
    SKILL = "skill"
    SUBAGENT = "subagent"


@dataclass(frozen=True)
class ArtifactProvenance:
    candidate_id: str
    evidence_refs: tuple[str, ...] = ()
    compiler_version: str = "1"
    policy_fingerprint: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evidence_refs",
            _string_tuple(self.evidence_refs, "evidence_refs"),
        )


@dataclass(frozen=True)
class RuleArtifact:
    artifact_id: str
    name: str
    description: str
    trigger: Mapping[str, Any]
    response: str
    verification: str
    activation: Mapping[str, Any] = field(default_factory=dict)
    provenance: ArtifactProvenance | None = None
    version: int = 1

    def __post_init__(self) -> None:
        _validate_positive_version(self.version)
        object.__setattr__(self, "trigger", freeze_json_value(self.trigger))
        object.__setattr__(self, "activation", freeze_json_value(self.activation))


@dataclass(frozen=True)
class SkillArtifact:
    artifact_id: str
    name: str
    description: str
    inputs: tuple[str, ...]
    steps: tuple[str, ...]
    completion_contract: str
    recovery: str
    required_tools: tuple[str, ...] = ()
    required_tool_groups: tuple[tuple[str, ...], ...] = ()
    activation: Mapping[str, Any] = field(default_factory=dict)
    provenance: ArtifactProvenance | None = None
    version: int = 1

    def __post_init__(self) -> None:
        _validate_positive_version(self.version)
        object.__setattr__(
            self,
            "inputs",
            _string_tuple(self.inputs, "inputs"),
        )
        object.__setattr__(
            self,
            "steps",
            _string_tuple(self.steps, "steps"),
        )
        object.__setattr__(
            self,
            "required_tools",
            _string_tuple(self.required_tools, "required_tools"),
        )
        object.__setattr__(
            self,
            "required_tool_groups",
            tuple(
                _string_tuple(group, "required_tool_groups")
                for group in self.required_tool_groups
            ),
        )
        object.__setattr__(self, "activation", freeze_json_value(self.activation))


@dataclass(frozen=True)
class SubagentArtifact:
    artifact_id: str
    name: str
    description: str
    system_prompt: str
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    allowed_tools: tuple[str, ...]
    success_condition: str
    failure_condition: str
    summary_contract: str
    isolated_context: bool = True
    max_calls_per_run: int = 1
    activation: Mapping[str, Any] = field(default_factory=dict)
    provenance: ArtifactProvenance | None = None
    version: int = 1

    def __post_init__(self) -> None:
        _validate_positive_version(self.version)
        object.__setattr__(
            self,
            "allowed_tools",
            _string_tuple(self.allowed_tools, "allowed_tools"),
        )
        object.__setattr__(
            self,
            "input_schema",
            freeze_json_value(self.input_schema),
        )
        object.__setattr__(
            self,
            "output_schema",
            freeze_json_value(self.output_schema),
        )
        object.__setattr__(self, "activation", freeze_json_value(self.activation))
        if not isinstance(self.isolated_context, bool):
            raise TypeError("isolated_context must be a boolean")
        if (
            not isinstance(self.max_calls_per_run, int)
            or isinstance(self.max_calls_per_run, bool)
            or self.max_calls_per_run < 1
        ):
            raise ValueError("max_calls_per_run must be positive")


Artifact: TypeAlias = RuleArtifact | SkillArtifact | SubagentArtifact

_ARTIFACT_KINDS: tuple[tuple[type[Any], ArtifactKind], ...] = (
    (RuleArtifact, ArtifactKind.RULE),
    (SkillArtifact, ArtifactKind.SKILL),
    (SubagentArtifact, ArtifactKind.SUBAGENT),
)


def artifact_kind(artifact: Artifact) -> ArtifactKind:
    """Return the execution boundary an artifact representation belongs to."""

    for artifact_class, kind in _ARTIFACT_KINDS:
        if isinstance(artifact, artifact_class):
            return kind
    raise TypeError(f"Unsupported artifact type: {type(artifact).__name__}")


def _validate_positive_version(version: int) -> None:
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError("Artifact version must be a positive integer")


@dataclass(frozen=True)
class ArtifactBundle:
    rules: tuple[RuleArtifact, ...] = ()
    skills: tuple[SkillArtifact, ...] = ()
    subagents: tuple[SubagentArtifact, ...] = ()
    schema_version: str = "2"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rules", tuple(self.rules))
        object.__setattr__(self, "skills", tuple(self.skills))
        object.__setattr__(self, "subagents", tuple(self.subagents))
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))
        artifacts = self.all_artifacts
        artifact_ids = [artifact.artifact_id for artifact in artifacts]
        if len(artifact_ids) != len(set(artifact_ids)):
            raise ValueError("Duplicate artifact IDs are not allowed")
        for label, typed_artifacts in (
            ("rule", self.rules),
            ("skill", self.skills),
            ("subagent", self.subagents),
        ):
            names = [artifact.name for artifact in typed_artifacts]
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate {label} names are not allowed")

    @property
    def all_artifacts(self) -> tuple[Artifact, ...]:
        return (*self.rules, *self.skills, *self.subagents)

    def with_artifact(self, artifact: Artifact) -> ArtifactBundle:
        rules = (
            _replace_version(self.rules, artifact)
            if isinstance(artifact, RuleArtifact)
            else self.rules
        )
        skills = (
            _replace_version(self.skills, artifact)
            if isinstance(artifact, SkillArtifact)
            else self.skills
        )
        subagents = (
            _replace_version(self.subagents, artifact)
            if isinstance(artifact, SubagentArtifact)
            else self.subagents
        )
        return ArtifactBundle(
            rules=rules,
            skills=skills,
            subagents=subagents,
            schema_version=self.schema_version,
            metadata=self.metadata,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ArtifactBundle:
        return cls(
            rules=tuple(_rule_from_dict(item) for item in value.get("rules", [])),
            skills=tuple(_skill_from_dict(item) for item in value.get("skills", [])),
            subagents=tuple(
                _subagent_from_dict(item) for item in value.get("subagents", [])
            ),
            schema_version=str(value.get("schema_version", "2")),
            metadata=dict(value.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, path: Path) -> ArtifactBundle:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "metadata": dict(self.metadata),
            "rules": [asdict(item) for item in self.rules],
            "skills": [asdict(item) for item in self.skills],
            "subagents": [asdict(item) for item in self.subagents],
        }

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _replace_version(
    artifacts: tuple[Artifact, ...],
    replacement: Artifact,
) -> tuple[Any, ...]:
    retained = tuple(
        artifact
        for artifact in artifacts
        if artifact.artifact_id != replacement.artifact_id
    )
    return (*retained, replacement)


def _provenance_from_dict(
    value: Mapping[str, Any] | None,
) -> ArtifactProvenance | None:
    if value is None:
        return None
    return ArtifactProvenance(
        candidate_id=str(value["candidate_id"]),
        evidence_refs=tuple(value.get("evidence_refs", ())),
        compiler_version=str(value.get("compiler_version", "1")),
        policy_fingerprint=str(value.get("policy_fingerprint", "")),
    )


def _rule_from_dict(value: Mapping[str, Any]) -> RuleArtifact:
    return RuleArtifact(
        artifact_id=str(value["artifact_id"]),
        name=str(value["name"]),
        description=str(value["description"]),
        trigger=dict(value["trigger"]),
        response=str(value["response"]),
        verification=str(value["verification"]),
        activation=dict(value.get("activation", {})),
        provenance=_provenance_from_dict(value.get("provenance")),
        version=value.get("version", 1),
    )


def _skill_from_dict(value: Mapping[str, Any]) -> SkillArtifact:
    return SkillArtifact(
        artifact_id=str(value["artifact_id"]),
        name=str(value["name"]),
        description=str(value["description"]),
        inputs=tuple(value.get("inputs", ())),
        steps=tuple(value.get("steps", ())),
        completion_contract=str(value["completion_contract"]),
        recovery=str(value["recovery"]),
        required_tools=tuple(value.get("required_tools", ())),
        required_tool_groups=tuple(
            tuple(group) for group in value.get("required_tool_groups", ())
        ),
        activation=dict(value.get("activation", {})),
        provenance=_provenance_from_dict(value.get("provenance")),
        version=value.get("version", 1),
    )


def _subagent_from_dict(value: Mapping[str, Any]) -> SubagentArtifact:
    return SubagentArtifact(
        artifact_id=str(value["artifact_id"]),
        name=str(value["name"]),
        description=str(value["description"]),
        system_prompt=str(value["system_prompt"]),
        input_schema=dict(value["input_schema"]),
        output_schema=dict(value["output_schema"]),
        allowed_tools=tuple(value.get("allowed_tools", ())),
        success_condition=str(value["success_condition"]),
        failure_condition=str(value["failure_condition"]),
        summary_contract=str(value["summary_contract"]),
        isolated_context=value.get("isolated_context", True),
        max_calls_per_run=value.get("max_calls_per_run", 1),
        activation=dict(value.get("activation", {})),
        provenance=_provenance_from_dict(value.get("provenance")),
        version=value.get("version", 1),
    )
