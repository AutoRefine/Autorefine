"""Bind dataset samples to evidence-linked replay cases."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from autorefine.artifacts import ArtifactBundle, ArtifactSelector
from autorefine.extraction import ArtifactCandidate
from autorefine.validation import (
    CaseConstructionError,
    ReplayCase,
    ReplayRole,
    ReplayRun,
)

from .models import CaseResult, DatasetSample, RunConfig, index_samples
from .protocols import AgentRunner, DatasetAdapter, Evaluator
from .serialization import stable_id


@dataclass(frozen=True)
class ReplayBinding:
    case_id: str
    sample_id: str
    role: ReplayRole
    evidence_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("case_id must not be empty")
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must not be empty")
        references = tuple(self.evidence_refs)
        if not references or any(
            not isinstance(reference, str) or not reference
            for reference in references
        ):
            raise ValueError("evidence_refs must contain non-empty strings")
        object.__setattr__(self, "evidence_refs", references)


def build_replay_cases(
    samples: tuple[DatasetSample, ...],
    bindings: tuple[ReplayBinding, ...],
) -> tuple[ReplayCase, ...]:
    indexed = index_samples(samples)
    case_ids = [binding.case_id for binding in bindings]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("replay case IDs must be unique")
    cases = []
    for binding in bindings:
        if binding.sample_id not in indexed:
            raise ValueError(f"Unknown replay sample: {binding.sample_id}")
        cases.append(
            ReplayCase(
                case_id=binding.case_id,
                role=binding.role,
                payload={"sample_id": binding.sample_id},
                evidence_refs=binding.evidence_refs,
            )
        )
    return tuple(cases)


class ReplayCaseBuilder:
    """Turn a candidate's cited evidence back into re-runnable dataset samples.

    Every trajectory record was produced by one harness case, so each recorded
    span identifies the sample to replay. Grouping by sample rather than by span
    is what makes the case set cover the whole of paper Eq.(4): one execution
    per sample, scored once against the active repository and once against the
    staged one.

    The results must cover every record the candidate can cite, since a record
    this builder never saw is indistinguishable from one that never ran.
    """

    def __init__(
        self,
        results: Iterable[CaseResult],
        samples: Iterable[DatasetSample],
    ) -> None:
        self._samples = tuple(samples)
        self._sample_by_ref = _index_sample_by_ref(
            results,
            index_samples(self._samples),
        )

    def build_replay_cases(
        self,
        candidate: ArtifactCandidate,
    ) -> tuple[ReplayCase, ...]:
        correction = self._group(candidate.correction_evidence, "correction")
        preservation = self._group(candidate.preservation_evidence, "preservation")
        overlap = sorted(set(correction) & set(preservation))
        if overlap:
            # A sample cannot be asked to improve and to stay unchanged at once.
            raise CaseConstructionError(
                "samples appear as both correction and preservation: "
                + ", ".join(overlap)
            )
        # The role stays out of the case ID, and the ID stays keyed on the
        # artifact rather than its name: a revision inheriting its predecessor's
        # cases must collide with them by sample, or one sample could be asked
        # to improve for one generation and to stay unchanged for the next.
        prefix = f"replay:{candidate.artifact.artifact_id}"
        bindings = tuple(
            ReplayBinding(
                case_id=f"{prefix}:{sample_id}",
                sample_id=sample_id,
                role=role,
                evidence_refs=references,
            )
            for role, grouped in (
                (ReplayRole.CORRECTION, correction),
                (ReplayRole.PRESERVATION, preservation),
            )
            for sample_id, references in sorted(grouped.items())
        )
        return build_replay_cases(self._samples, bindings)

    def _group(
        self,
        references: Iterable[str],
        role: str,
    ) -> dict[str, tuple[str, ...]]:
        grouped: dict[str, list[str]] = {}
        unresolved: list[str] = []
        for reference in references:
            sample_id = self._sample_by_ref.get(reference)
            if sample_id is None:
                unresolved.append(reference)
                continue
            grouped.setdefault(sample_id, []).append(reference)
        if unresolved:
            raise CaseConstructionError(
                f"{role} evidence has no replayable sample: "
                + ", ".join(sorted(unresolved))
            )
        return {
            sample_id: tuple(sorted(set(items)))
            for sample_id, items in grouped.items()
        }


def _index_sample_by_ref(
    results: Iterable[CaseResult],
    samples: Mapping[str, DatasetSample],
) -> dict[str, str]:
    """Map every recorded evidence span to the sample that produced it.

    Indexing the span reference itself, rather than splitting a record ID off
    its front, means a citation to a span that was never recorded stays
    unresolvable here instead of silently replaying some other sample.
    """

    index: dict[str, str] = {}
    for result in results:
        if result.sample_id not in samples:
            raise ValueError(
                f"Case result {result.case_id} references an unknown sample: "
                + result.sample_id
            )
        for span in result.trajectory.spans:
            if index.setdefault(span.ref, result.sample_id) != result.sample_id:
                raise ValueError(
                    f"Evidence span {span.ref} maps to two dataset samples"
                )
    return index


class HarnessReplayRunner:
    """Score one replay case by re-running its sample against a given bundle.

    The bundle is the only thing that differs between the active and staged
    execution, so the score difference paper Eq.(4) reads is attributable to the
    candidate artifact and nothing else. The two executions therefore carry
    distinct bundle identities in their config: a runner that memoizes on the
    config it was handed must not answer both of them from one cached run.

    Any failure is reported as an errored run rather than raised, because an
    unscoreable case must block admission instead of aborting the experiment.
    """

    def __init__(
        self,
        adapter: DatasetAdapter,
        runner: AgentRunner,
        evaluator: Evaluator,
        config: RunConfig,
        selector: ArtifactSelector | None = None,
        fallback_score_key: str = "",
    ) -> None:
        self._adapter = adapter
        self._runner = runner
        self._evaluator = evaluator
        self._config = config
        self._selector = selector or ArtifactSelector()
        self._fallback_score_key = fallback_score_key
        self._samples = index_samples(adapter.samples())

    def run(
        self,
        case: ReplayCase,
        artifact_bundle: ArtifactBundle,
    ) -> ReplayRun:
        try:
            sample = self._samples[_sample_id(case)]
            config = replace(
                self._config,
                case_id=case.case_id,
                artifact_bundle_id=stable_id(artifact_bundle.to_dict()),
            )
            request = self._adapter.build_request(sample, config)
            if request.sample_id != sample.sample_id:
                raise ValueError(
                    f"adapter built a request for {request.sample_id} "
                    f"while replaying {sample.sample_id}"
                )
            features = self._adapter.features(sample, request, config)
            selection = self._selector.select(artifact_bundle, features)
            run = self._runner.run(request, selection.bundle, config)
            if run.error is not None:
                return ReplayRun(case.case_id, 0.0, error=run.error)
            evaluation = self._evaluator.evaluate(sample, run, config)
            return ReplayRun(
                case.case_id,
                _score(evaluation, self._fallback_score_key),
            )
        except Exception as error:  # noqa: BLE001
            return ReplayRun(
                case.case_id,
                0.0,
                error=f"{type(error).__name__}: {error}",
            )


def _sample_id(case: ReplayCase) -> str:
    payload = case.payload
    if not isinstance(payload, Mapping):
        raise TypeError("replay payload must be an object")
    sample_id = payload["sample_id"]
    if not isinstance(sample_id, str):
        raise TypeError("replay sample_id must be a string")
    return sample_id


def _score(evaluation: object, fallback_score_key: str) -> float:
    """Prefer the declared pass verdict, since Eq.(4) compares task outcomes."""

    passed = getattr(evaluation, "passed", None)
    if passed is not None:
        return 1.0 if passed else 0.0
    if not fallback_score_key:
        raise ValueError(
            "evaluation reported no pass verdict and no fallback_score_key is set"
        )
    scores = getattr(evaluation, "scores", {})
    return float(scores[fallback_score_key])
