"""Dataset-independent experiment records."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from autorefine.artifacts.models import freeze_json_value
from autorefine.extraction.models import TrajectoryRecord


@dataclass(frozen=True)
class DatasetSample:
    sample_id: str
    payload: Any
    expected: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must not be empty")
        object.__setattr__(self, "payload", freeze_json_value(self.payload))
        object.__setattr__(self, "expected", freeze_json_value(self.expected))
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


def index_samples(samples: Iterable[DatasetSample]) -> dict[str, DatasetSample]:
    """Index samples by ID, refusing a dataset that repeats one.

    Silently keeping the last of two samples sharing an ID would let a replay
    case name a task nobody chose.
    """

    sample_tuple = tuple(samples)
    indexed = {sample.sample_id: sample for sample in sample_tuple}
    if len(indexed) != len(sample_tuple):
        raise ValueError("dataset sample IDs must be unique")
    return indexed


@dataclass(frozen=True)
class AgentRequest:
    sample_id: str
    payload: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must not be empty")
        object.__setattr__(self, "payload", freeze_json_value(self.payload))
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


@dataclass(frozen=True)
class RunConfig:
    condition: str
    seed: int
    metadata: Mapping[str, Any] = field(default_factory=dict)
    manifest_id: str = ""
    artifact_bundle_id: str = ""
    case_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.condition, str) or not self.condition.strip():
            raise ValueError("condition must not be empty")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError("seed must be an integer")
        for field_name, value in (
            ("manifest_id", self.manifest_id),
            ("artifact_bundle_id", self.artifact_bundle_id),
            ("case_id", self.case_id),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


@dataclass(frozen=True)
class AgentEvent:
    sequence: int
    event_type: str
    payload: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sequence, int) or isinstance(self.sequence, bool):
            raise TypeError("event sequence must be an integer")
        if self.sequence < 0:
            raise ValueError("event sequence must not be negative")
        if not isinstance(self.event_type, str) or not self.event_type.strip():
            raise ValueError("event_type must not be empty")
        object.__setattr__(self, "payload", freeze_json_value(self.payload))
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


@dataclass(frozen=True)
class AgentRun:
    output: Any = None
    events: tuple[AgentEvent, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None

    def __post_init__(self) -> None:
        sequences = [event.sequence for event in self.events]
        if len(sequences) != len(set(sequences)):
            raise ValueError("agent event sequences must be unique")
        if sequences != sorted(sequences):
            raise ValueError("agent events must be ordered by sequence")
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "output", freeze_json_value(self.output))
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


@dataclass(frozen=True)
class EvaluationResult:
    scores: Mapping[str, float] = field(default_factory=dict)
    passed: bool | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        invalid_score = any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in self.scores.values()
        )
        if invalid_score:
            raise TypeError("evaluation scores must be finite numbers")
        if self.passed is not None and not isinstance(self.passed, bool):
            raise TypeError("evaluation passed must be a boolean or None")
        object.__setattr__(self, "scores", freeze_json_value(self.scores))
        object.__setattr__(self, "details", freeze_json_value(self.details))


@dataclass(frozen=True)
class ExperimentManifest:
    manifest_id: str
    dataset_name: str
    dataset_version: str
    split: str
    conditions: tuple[str, ...]
    seeds: tuple[int, ...]
    sample_ids: tuple[str, ...]
    artifact_bundle_ids: Mapping[str, str]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = "1"

    def __post_init__(self) -> None:
        for field_name, value in (
            ("manifest_id", self.manifest_id),
            ("dataset_name", self.dataset_name),
            ("dataset_version", self.dataset_version),
            ("split", self.split),
            ("schema_version", self.schema_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must not be empty")
        object.__setattr__(self, "conditions", tuple(self.conditions))
        object.__setattr__(self, "seeds", tuple(self.seeds))
        object.__setattr__(self, "sample_ids", tuple(self.sample_ids))
        if (
            not self.conditions
            or len(self.conditions) != len(set(self.conditions))
            or any(
                not isinstance(item, str) or not item.strip()
                for item in self.conditions
            )
        ):
            raise ValueError("conditions must be unique non-empty strings")
        if (
            not self.seeds
            or len(self.seeds) != len(set(self.seeds))
            or any(
                not isinstance(item, int) or isinstance(item, bool)
                for item in self.seeds
            )
        ):
            raise ValueError("seeds must be unique integers")
        if (
            not self.sample_ids
            or len(self.sample_ids) != len(set(self.sample_ids))
            or any(
                not isinstance(item, str) or not item.strip()
                for item in self.sample_ids
            )
        ):
            raise ValueError("sample_ids must be unique non-empty strings")
        if set(self.artifact_bundle_ids) != set(self.conditions):
            raise ValueError("artifact bundle IDs must match conditions")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in self.artifact_bundle_ids.values()
        ):
            raise ValueError("artifact bundle IDs must be non-empty strings")
        object.__setattr__(
            self,
            "artifact_bundle_ids",
            freeze_json_value(self.artifact_bundle_ids),
        )
        object.__setattr__(self, "metadata", freeze_json_value(self.metadata))


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    manifest_id: str
    sample_id: str
    config: RunConfig
    request: AgentRequest
    selected_artifact_ids: tuple[str, ...]
    selection_decisions: tuple[Mapping[str, Any], ...]
    run: AgentRun
    evaluation: EvaluationResult
    trajectory: TrajectoryRecord

    def __post_init__(self) -> None:
        for field_name, value in (
            ("case_id", self.case_id),
            ("manifest_id", self.manifest_id),
            ("sample_id", self.sample_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must not be empty")
        object.__setattr__(
            self,
            "selected_artifact_ids",
            tuple(self.selected_artifact_ids),
        )
        object.__setattr__(
            self,
            "selection_decisions",
            tuple(freeze_json_value(item) for item in self.selection_decisions),
        )
