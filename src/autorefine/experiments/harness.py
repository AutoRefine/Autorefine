"""Orchestration for dataset-independent experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from autorefine.artifacts import ArtifactBundle, ArtifactSelector
from autorefine.extraction import RecordOutcome, TrajectoryRecord

from .models import (
    CaseResult,
    DatasetSample,
    ExperimentManifest,
    RunConfig,
    index_samples,
)
from .protocols import AgentRunner, DatasetAdapter, Evaluator, TrajectoryConverter
from .serialization import stable_id


class ExperimentHarness:
    def __init__(
        self,
        adapter: DatasetAdapter,
        runner: AgentRunner,
        evaluator: Evaluator,
        trajectory_converter: TrajectoryConverter,
        artifact_selector: ArtifactSelector | None = None,
    ) -> None:
        self._adapter = adapter
        self._runner = runner
        self._evaluator = evaluator
        self._trajectory_converter = trajectory_converter
        self._artifact_selector = artifact_selector or ArtifactSelector()

    def run(
        self,
        conditions: Mapping[str, ArtifactBundle],
        seeds: Sequence[int],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[ExperimentManifest, tuple[CaseResult, ...]]:
        normalized_conditions = _normalize_conditions(conditions)
        if any(
            not isinstance(seed, int) or isinstance(seed, bool)
            for seed in seeds
        ):
            raise TypeError("seeds must be integers")
        normalized_seeds = tuple(sorted(set(seeds)))
        if not normalized_seeds:
            raise ValueError("at least one seed is required")

        samples = tuple(self._adapter.samples())
        if not samples:
            raise ValueError("dataset adapter returned no samples")
        index_samples(samples)
        manifest = _build_manifest(
            dataset_name=self._adapter.name,
            dataset_version=self._adapter.version,
            split=self._adapter.split,
            sample_ids=tuple(sample.sample_id for sample in samples),
            conditions=normalized_conditions,
            seeds=normalized_seeds,
            metadata=dict(metadata or {}),
        )
        results = tuple(
            self._run_case(manifest, sample, condition, bundle, seed)
            for sample in samples
            for condition, bundle in normalized_conditions.items()
            for seed in normalized_seeds
        )
        return manifest, results

    def _run_case(
        self,
        manifest: ExperimentManifest,
        sample: DatasetSample,
        condition: str,
        bundle: ArtifactBundle,
        seed: int,
    ) -> CaseResult:
        case_id = stable_id(
            {
                "manifest_id": manifest.manifest_id,
                "sample_id": sample.sample_id,
                "condition": condition,
                "seed": seed,
            }
        )
        config = RunConfig(
            condition=condition,
            seed=seed,
            metadata=manifest.metadata,
            manifest_id=manifest.manifest_id,
            artifact_bundle_id=manifest.artifact_bundle_ids[condition],
            case_id=case_id,
        )
        request = self._adapter.build_request(sample, config)
        if request.sample_id != sample.sample_id:
            raise ValueError("request sample_id must match its dataset sample")
        features = self._adapter.features(sample, request, config)
        selection = self._artifact_selector.select(bundle, features)
        run = self._runner.run(request, selection.bundle, config)
        evaluation = self._evaluator.evaluate(sample, run, config)
        trajectory = self._trajectory_converter.convert(
            sample,
            request,
            run,
            evaluation,
            config,
        )
        _validate_trajectory(
            config,
            evaluation.passed,
            trajectory,
        )
        return CaseResult(
            case_id=case_id,
            manifest_id=manifest.manifest_id,
            sample_id=sample.sample_id,
            config=config,
            request=request,
            selected_artifact_ids=tuple(
                artifact.artifact_id
                for artifact in selection.bundle.all_artifacts
            ),
            selection_decisions=selection.decisions,
            run=run,
            evaluation=evaluation,
            trajectory=trajectory,
        )


def _normalize_conditions(
    conditions: Mapping[str, ArtifactBundle],
) -> dict[str, ArtifactBundle]:
    if not conditions:
        raise ValueError("at least one condition is required")
    if any(
        not isinstance(name, str) or not name.strip()
        for name in conditions
    ):
        raise ValueError("condition names must not be empty")
    if any(not isinstance(bundle, ArtifactBundle) for bundle in conditions.values()):
        raise TypeError("each condition must map to an ArtifactBundle")
    return {name: conditions[name] for name in sorted(conditions)}


def _validate_trajectory(
    config: RunConfig,
    passed: bool | None,
    trajectory: TrajectoryRecord,
) -> None:
    if not isinstance(trajectory, TrajectoryRecord):
        raise TypeError(
            "trajectory converter must return a TrajectoryRecord"
        )
    if trajectory.record_id != config.case_id:
        raise ValueError(
            "trajectory record_id must match the experiment case_id"
        )
    if passed is None:
        return
    expected_outcome = (
        RecordOutcome.SUCCESS if passed else RecordOutcome.FAILURE
    )
    if trajectory.outcome is not expected_outcome:
        raise ValueError(
            "trajectory outcome must match the evaluation pass result"
        )


def _build_manifest(
    *,
    dataset_name: str,
    dataset_version: str,
    split: str,
    sample_ids: tuple[str, ...],
    conditions: Mapping[str, ArtifactBundle],
    seeds: tuple[int, ...],
    metadata: Mapping[str, Any],
) -> ExperimentManifest:
    if not dataset_name.strip():
        raise ValueError("dataset name must not be empty")
    if not dataset_version.strip():
        raise ValueError("dataset version must not be empty")
    if not split.strip():
        raise ValueError("dataset split must not be empty")
    bundle_ids = {
        condition: stable_id(bundle.to_dict())
        for condition, bundle in conditions.items()
    }
    identity = {
        "schema_version": "1",
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "split": split,
        "sample_ids": sample_ids,
        "artifact_bundle_ids": bundle_ids,
        "conditions": sorted(conditions),
        "seeds": seeds,
        "metadata": metadata,
    }
    return ExperimentManifest(
        manifest_id=stable_id(identity),
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        split=split,
        conditions=tuple(conditions),
        seeds=seeds,
        sample_ids=sample_ids,
        artifact_bundle_ids=bundle_ids,
        metadata=metadata,
    )
