"""Extension points implemented by dataset and runtime integrations."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol

from autorefine.artifacts import ArtifactBundle
from autorefine.extraction import TrajectoryRecord

from .models import (
    AgentRequest,
    AgentRun,
    DatasetSample,
    EvaluationResult,
    RunConfig,
)


class DatasetAdapter(Protocol):
    @property
    def name(self) -> str:
        """Return the stable dataset name."""

    @property
    def version(self) -> str:
        """Return a stable dataset version or content digest."""

    @property
    def split(self) -> str:
        """Return the dataset split represented by this adapter."""

    def samples(self) -> Iterable[DatasetSample]:
        """Yield normalized samples in execution order."""

    def build_request(
        self,
        sample: DatasetSample,
        config: RunConfig,
    ) -> AgentRequest:
        """Translate a sample into the request consumed by an agent."""

    def features(
        self,
        sample: DatasetSample,
        request: AgentRequest,
        config: RunConfig,
    ) -> Mapping[str, Any]:
        """Return observable features used for artifact activation."""


class AgentRunner(Protocol):
    def run(
        self,
        request: AgentRequest,
        artifacts: ArtifactBundle,
        config: RunConfig,
    ) -> AgentRun:
        """Execute one request with the selected artifacts."""


class Evaluator(Protocol):
    def evaluate(
        self,
        sample: DatasetSample,
        run: AgentRun,
        config: RunConfig,
    ) -> EvaluationResult:
        """Evaluate one completed agent run."""


class TrajectoryConverter(Protocol):
    def convert(
        self,
        sample: DatasetSample,
        request: AgentRequest,
        run: AgentRun,
        evaluation: EvaluationResult,
        config: RunConfig,
    ) -> TrajectoryRecord:
        """Return a trajectory whose record_id equals config.case_id."""
