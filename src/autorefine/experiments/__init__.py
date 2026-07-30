"""Public contracts for repeatable multi-dataset experiments."""

from .conditions import (
    FULL_AUTOREFINE,
    TABLE_2_CONDITIONS,
    AblationCondition,
    AblationGroup,
    condition,
)
from .harness import ExperimentHarness
from .models import (
    AgentEvent,
    AgentRequest,
    AgentRun,
    CaseResult,
    DatasetSample,
    EvaluationResult,
    ExperimentManifest,
    RunConfig,
)
from .protocols import AgentRunner, DatasetAdapter, Evaluator, TrajectoryConverter
from .replay import (
    HarnessReplayRunner,
    ReplayBinding,
    ReplayCaseBuilder,
    build_replay_cases,
)
from .serialization import canonical_json, to_jsonable, write_json, write_jsonl

__all__ = [
    "FULL_AUTOREFINE",
    "TABLE_2_CONDITIONS",
    "AblationCondition",
    "AblationGroup",
    "AgentEvent",
    "AgentRequest",
    "AgentRun",
    "AgentRunner",
    "CaseResult",
    "DatasetAdapter",
    "DatasetSample",
    "EvaluationResult",
    "Evaluator",
    "ExperimentHarness",
    "ExperimentManifest",
    "HarnessReplayRunner",
    "ReplayBinding",
    "ReplayCaseBuilder",
    "RunConfig",
    "TrajectoryConverter",
    "build_replay_cases",
    "canonical_json",
    "condition",
    "to_jsonable",
    "write_json",
    "write_jsonl",
]
