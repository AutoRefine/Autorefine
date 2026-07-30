"""End-to-end self-verification of the AutoRefine lifecycle.

Run it with::

    PYTHONPATH=src python examples/run_lifecycle.py

Every claim below is an assertion, so a regression exits non-zero rather than
printing something reassuring.

The dataset, the agent, the evaluator, and the text model are stubbed *here*
rather than in the library on purpose. Benchmark integration is a separate
concern with its own fidelity requirements, and a stub that shipped inside the
package would eventually be mistaken for one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

from autorefine.artifacts import ArtifactBundle, ArtifactRepository, ArtifactSelector
from autorefine.artifacts.models import ArtifactKind, artifact_kind
from autorefine.experiments import (
    FULL_AUTOREFINE,
    TABLE_2_CONDITIONS,
    AblationGroup,
    AgentRequest,
    AgentRun,
    DatasetSample,
    EvaluationResult,
    ExperimentHarness,
    HarnessReplayRunner,
    ReplayCaseBuilder,
    RunConfig,
    condition,
)
from autorefine.extraction import (
    BoundaryCompiler,
    ExtractionPipeline,
    StructuredCandidateGenerator,
    StructuredTrajectoryAnalyzer,
)
from autorefine.extraction.models import (
    SPECIFICATION_EVIDENCE_FIELDS,
    ArtifactCandidate,
    DeferredIntervention,
    EvidenceSpan,
    RecordOutcome,
    TrajectoryRecord,
)
from autorefine.extraction.policy import (
    DEFAULT_COMPILATION_POLICY,
    RUNTIME_MINIMALITY_ORDER,
)
from autorefine.lifecycle import (
    CheckpointStatus,
    CompositeAdmissionCaseBuilder,
    LifecycleExperiment,
)
from autorefine.validation import (
    AdmissionService,
    ArtifactContractRunner,
    ContractCaseBuilder,
    ContractGate,
    ReplaySuite,
)
from autorefine.validation.policy import DEFAULT_ADMISSION_POLICY

# --- the toy domain ----------------------------------------------------------
# One observable activation, no declared state, one dependent decision. A Rule
# can close this specification, which is what makes the minimality order of
# Eq.(3) observable: every ablation below changes the answer, not the fixture.

ACTIVATION = {"all": [{"field": "tool", "op": "eq", "value": "search"}]}
BOUNDARY_ACTIVATION = {"all": [{"field": "tool", "op": "eq", "value": "plan"}]}
OBSERVATIONS = ("tool", "result_count")
TRIGGER = {
    "all": [
        {"field": "tool", "op": "eq", "value": "search"},
        {"field": "result_count", "op": "lt", "value": 1},
    ]
}
OBJECTIVE = "retry a search that returned nothing with a tighter query"
COMPLETION = "the retried search returns at least one result"
DECISION = "retry the search"
DESCRIPTION = "Retry an empty search with a tighter query."
SPECIFICATION_ID = "I1"
CLUSTER_ID = "c1"

# The runtime name of the artifact is the only guidance the stub agent reads, so
# each name below selects which samples the artifact can solve.
REFERENCE_NAME = "narrow the search"
REVISION_NAME = "narrow the search twice"
REGRESSING_NAME = "narrow the search greedily"

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "exhausted"]},
        "query": {"type": "string"},
    },
    "required": ["status", "query"],
    "additionalProperties": False,
}

SAMPLES = (
    DatasetSample("s-fail", {"query": "hotels"}),
    DatasetSample("s-ok", {"query": "hotels in lisbon under 90 eur"}),
    DatasetSample("s-near", {"query": "hostels in porto under 40 eur"}),
    DatasetSample("s-hard", {"query": "flights"}),
)


class StubDataset:
    name = "stub-search"
    version = "1"
    split = "train"

    def samples(self):
        return SAMPLES

    def build_request(self, sample, config):
        return AgentRequest(sample.sample_id, sample.payload)

    def features(self, sample, request, config):
        # Every sample matches the activation predicate, including the ones the
        # artifact must leave alone. Features that varied per sample would let a
        # non-matching activation hide a masked or regressing artifact, and the
        # availability ablation would then measure retrieval of nothing.
        return {"tool": "search", "result_count": 0}


class StubAgent:
    """Solve a sample only when the selected artifacts carry the right guidance.

    Each sample keys on a distinct token, so which artifacts were selected is
    the only thing that decides an outcome. That is what makes a replay score
    difference attributable to the staged artifact and to nothing else.
    """

    def run(self, request, artifacts, config):
        guidance = _tokens(
            " ".join(
                f"{artifact.name} {artifact.description}"
                for artifact in artifacts.all_artifacts
            )
        )
        solved = {
            "s-fail": "narrow" in guidance,
            "s-hard": "twice" in guidance,
            "s-ok": "greedily" not in guidance,
            "s-near": "greedily" not in guidance,
        }[request.sample_id]
        return AgentRun(output={"solved": solved})


class StubEvaluator:
    def evaluate(self, sample, run, config):
        solved = bool(run.output["solved"])
        return EvaluationResult(scores={"solved": float(solved)}, passed=solved)


class StubTrajectoryConverter:
    def convert(self, sample, request, run, evaluation, config):
        outcome = (
            RecordOutcome.SUCCESS if evaluation.passed else RecordOutcome.FAILURE
        )
        return TrajectoryRecord(
            record_id=config.case_id,
            outcome=outcome,
            spans=tuple(
                EvidenceSpan(config.case_id, span_id, content, outcome)
                for span_id, content in (
                    ("step", f"searched for {sample.payload['query']}"),
                    ("verdict", f"solved={run.output['solved']}"),
                )
            ),
            task=sample.payload,
        )


@dataclass(frozen=True, kw_only=True)
class StubModel:
    """Stand in for the analyzer and the generator with fixed, valid output.

    The stub cites one neighboring success rather than every success in the
    batch. Citing all of them would make each batch propose the same case set,
    and a revision would then never leave an inherited case to observe.
    """

    artifact_name: str = REFERENCE_NAME
    declared_type: str = "rule"
    close_completion: bool = True
    undeclared_subagent_input: bool = False
    successes_as_boundaries: bool = False
    pair_defect: Literal["", "predicate", "missing"] = ""

    def __call__(self, system: str, user: str) -> str:
        # Dispatch on the payload rather than on the prompt: the prompt wording
        # is documentation and is free to change, the two request shapes are not.
        payload = json.loads(user)
        value = (
            self._analysis(payload)
            if "records" in payload
            else self._proposal(payload)
        )
        return json.dumps(value)

    def _analysis(self, payload):
        records = payload["records"]
        refs = {
            record["record_id"]: [
                f"{record['record_id']}:{span['span_id']}"
                for span in record["spans"]
            ]
            for record in records
        }
        by_outcome = {
            outcome: [
                record["record_id"]
                for record in records
                if record["outcome"] == outcome
            ]
            for outcome in ("failure", "success")
        }
        boundaries = (
            by_outcome["success"] if self.successes_as_boundaries else []
        )
        members = [
            record["record_id"]
            for record in records
            if record["record_id"] not in boundaries
        ]
        preserved = boundaries or [
            record_id
            for record_id in by_outcome["success"]
            if record_id in members
        ][:1]
        member_refs = [reference for item in members for reference in refs[item]]
        specification = {
            "specification_id": SPECIFICATION_ID,
            "activation": ACTIVATION,
            "objective": OBJECTIVE,
            "required_observations": list(OBSERVATIONS),
            "state_requirements": [],
            "dependent_decisions": [DECISION],
            "completion_condition": COMPLETION,
            "correction_evidence": [
                reference
                for item in by_outcome["failure"]
                for reference in refs[item]
            ],
            "preservation_evidence": [
                reference for item in preserved for reference in refs[item]
            ],
            "field_evidence": {
                field_name: member_refs
                for field_name in SPECIFICATION_EVIDENCE_FIELDS
            },
            "artifact_type": self.declared_type,
        }
        active = payload["active_artifacts"]
        if active:
            specification["revises"] = active[0]["artifact_id"]
        return {
            "descriptors": [
                self._descriptor(item, refs[item], item in boundaries)
                for item in refs
            ],
            "compatibility": self._compatibility(members, refs),
            "clusters": [
                {
                    "cluster_id": CLUSTER_ID,
                    "record_ids": members,
                    "specification": specification,
                }
            ],
            "negative_boundaries": [
                {
                    "cluster_id": CLUSTER_ID,
                    "record_id": item,
                    "reason": "already-correct behavior outside the activation",
                    "evidence_refs": refs[item],
                }
                for item in boundaries
            ],
        }

    def _compatibility(self, members, refs):
        pairs = list(combinations(members, 2))
        if self.pair_defect == "missing":
            pairs = pairs[1:]
        judgments = []
        for index, (left, right) in enumerate(pairs):
            judgments.append(
                {
                    "left_record_id": left,
                    "right_record_id": right,
                    "evidence_refs": [*refs[left], *refs[right]],
                    "activation_equivalent": True,
                    "objective_equivalent": not (
                        self.pair_defect == "predicate" and index == 0
                    ),
                    "state_compatible": True,
                    "decision_completion_compatible": True,
                }
            )
        return judgments

    def _descriptor(self, record_id, references, boundary):
        return {
            "record_id": record_id,
            "activation": BOUNDARY_ACTIVATION if boundary else ACTIVATION,
            "objective": OBJECTIVE,
            "state_requirements": [],
            "dependent_decisions": [DECISION],
            "completion_condition": COMPLETION,
            "evidence_refs": list(references),
        }

    def _proposal(self, payload):
        specification = payload["specification"]
        evidence = [
            *specification["correction_evidence"],
            *specification["preservation_evidence"],
        ]
        return {
            "name": self.artifact_name,
            "description": DESCRIPTION,
            "contract": self._contract(payload["artifact_type"]),
            "coverage": {
                "observations": specification["required_observations"],
                "state_variables": [
                    f"{item['name']}@{item['lifetime']}"
                    for item in specification["state_requirements"]
                ],
                "decisions": specification["dependent_decisions"],
                "completion": self.close_completion,
                "evidence": {
                    dimension: evidence
                    for dimension in (
                        "observation",
                        "state",
                        "decision",
                        "completion",
                    )
                },
            },
        }

    def _contract(self, artifact_type):
        if artifact_type == "rule":
            return {
                "trigger": TRIGGER,
                "response": "rewrite the query with the missing constraint",
                "verification": COMPLETION,
            }
        if artifact_type == "skill":
            return {
                "inputs": ["query"],
                "steps": [
                    "read the query that returned nothing",
                    "add the constraint the task states",
                    "re-issue the search",
                ],
                "completion_contract": COMPLETION,
                "recovery": "report the last query and why nothing matched",
                "required_tools": ["search"],
            }
        return {
            "system_prompt": "Narrow the query until the search returns a hit.",
            "input_schema": self._input_schema(),
            "output_schema": OUTPUT_SCHEMA,
            "allowed_tools": ["search"],
            "success_condition": "status is ok",
            "failure_condition": "status is exhausted",
            "summary_contract": "return the final query and the status",
            "isolated_context": True,
            "max_calls_per_run": 2,
        }

    def _input_schema(self):
        # A field required but never declared closes compilation, because the
        # structure check never compares "required" against "properties", and
        # then fails every contract probe against the runtime's own validator.
        required = (
            ["query", "parent_state"]
            if self.undeclared_subagent_input
            else ["query"]
        )
        return {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": required,
            "additionalProperties": False,
        }


DATASET = StubDataset()
AGENT = StubAgent()
EVALUATOR = StubEvaluator()
CONVERTER = StubTrajectoryConverter()
HARNESS = ExperimentHarness(DATASET, AGENT, EVALUATOR, CONVERTER)


def _tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.casefold()))


def _outcomes(results):
    return {result.sample_id: result.evaluation.passed for result in results}


def _solves(sample_id: str, bundle: ArtifactBundle) -> bool:
    """Score one sample against one bundle, outside any gate."""

    sample = {item.sample_id: item for item in SAMPLES}[sample_id]
    config = RunConfig(condition="probe", seed=0)
    request = DATASET.build_request(sample, config)
    features = DATASET.features(sample, request, config)
    selection = ArtifactSelector().select(bundle, features)
    run = AGENT.run(request, selection.bundle, config)
    return bool(EVALUATOR.evaluate(sample, run, config).passed)


def _extract(records, *, model, compilation=DEFAULT_COMPILATION_POLICY):
    pipeline = ExtractionPipeline(
        BoundaryCompiler(StructuredCandidateGenerator(model), compilation),
        StructuredTrajectoryAnalyzer(model, compilation),
    )
    return pipeline.run(records)


def _lifecycle(
    results,
    *,
    model,
    compilation=DEFAULT_COMPILATION_POLICY,
    admission=DEFAULT_ADMISSION_POLICY,
    repository=None,
):
    """Wire one full lifecycle: extraction, both gates, and the repository."""

    repository = repository or ArtifactRepository()
    service = AdmissionService(
        repository,
        ContractGate(ArtifactContractRunner()),
        ReplaySuite(
            HarnessReplayRunner(
                DATASET,
                AGENT,
                EVALUATOR,
                RunConfig(condition="replay", seed=0),
            )
        ),
        policy=admission,
    )
    experiment = LifecycleExperiment(
        ExtractionPipeline(
            BoundaryCompiler(StructuredCandidateGenerator(model), compilation),
            StructuredTrajectoryAnalyzer(model, compilation),
        ),
        service,
        CompositeAdmissionCaseBuilder(
            ContractCaseBuilder(),
            ReplayCaseBuilder(results, SAMPLES),
        ),
    )
    return repository, experiment


def baseline_run():
    """Collect the trajectories every later section learns from."""

    manifest, results = HARNESS.run({"baseline": ArtifactBundle()}, seeds=[0])
    assert manifest.sample_ids == tuple(item.sample_id for item in SAMPLES)
    assert _outcomes(results) == {
        "s-fail": False,
        "s-hard": False,
        "s-ok": True,
        "s-near": True,
    }, _outcomes(results)
    assert all(result.selected_artifact_ids == () for result in results)
    return results


def reference_batch(results, records):
    """Compile, validate, and activate one artifact from the batch."""

    repository, experiment = _lifecycle(results, model=StubModel())
    (checkpoint,) = experiment.run(records).checkpoints
    assert checkpoint.status is CheckpointStatus.ACTIVATED, checkpoint.reasons
    assert checkpoint.artifact_version == 1
    assert checkpoint.predecessor_version is None
    assert checkpoint.inherited_replay_case_ids == ()
    assert checkpoint.bypassed_checks == ()
    assert checkpoint.suppressed_reasons == ()

    artifact_id = checkpoint.artifact_id
    prefix = f"replay:{artifact_id}"
    assert checkpoint.replay_case_ids == (
        f"{prefix}:s-fail",
        f"{prefix}:s-hard",
        f"{prefix}:s-ok",
    ), checkpoint.replay_case_ids
    assert checkpoint.replayed_case_ids == checkpoint.replay_case_ids

    active = repository.active
    assert artifact_kind(active.artifact(artifact_id)) is ArtifactKind.RULE
    assert active.artifact(artifact_id).version == 1
    # Eq.(4) sums the correction deltas rather than requiring each one, so an
    # artifact that fixed s-fail is admissible while s-hard stays unsolved.
    assert _solves("s-fail", active.bundle)
    assert not _solves("s-hard", active.bundle)
    return repository, artifact_id


def evidence_invariant(records):
    """Every accepted specification cites a failure and a success.

    Where the success comes from is the part that is easy to get wrong. A
    cluster of failures alone is admissible, as long as a declared negative
    boundary supplies the preservation half: the paper pairs neighboring
    successes with negative-boundary cases, and both are grounds to preserve.
    """

    outcome_by_ref = {
        span.ref: record.outcome for record in records for span in record.spans
    }

    def check(report):
        (specification,) = report.specifications
        assert any(
            outcome_by_ref[reference] is RecordOutcome.FAILURE
            for reference in specification.correction_evidence
        )
        assert any(
            outcome_by_ref[reference] is RecordOutcome.SUCCESS
            for reference in specification.preservation_evidence
        )
        return specification

    check(_extract(records, model=StubModel()))

    # This model kept every success out of the cluster, so the whole preservation
    # half of its specification has to come from negative boundaries.
    boundary_report = _extract(
        records,
        model=StubModel(successes_as_boundaries=True),
    )
    specification = check(boundary_report)
    boundaries = {
        boundary.record_id
        for boundary in boundary_report.analysis.negative_boundaries
    }
    assert boundaries
    assert {
        reference.split(":")[0]
        for reference in specification.preservation_evidence
    } == boundaries


def clustering_controller(records):
    """Eq.(5) is decided pair by pair, not asserted by the cluster as a whole.

    A cluster is only as sound as every pair inside it, so one unequal objective
    and one unjudged pair have the same consequence: the cluster is deferred and
    its records stay unclustered. Dropping the offending member instead would be
    a best-effort repair of a proposal the model got wrong.
    """

    reports = {
        defect: _extract(records, model=StubModel(pair_defect=defect))
        for defect in ("predicate", "missing")
    }
    for defect, expected in (
        ("predicate", "corrective objectives differ"),
        ("missing", "missing compatibility judgment"),
    ):
        report = reports[defect]
        assert report.specifications == (), defect
        assert report.results == (), defect
        reasons = [deferral.reason for deferral in report.analysis.deferrals]
        assert any(expected in reason for reason in reasons), (defect, reasons)

    # Every record the deferred cluster claimed is accounted for, so a refused
    # cluster loses its own batch rather than the records' place in the next one.
    covered = {
        record_id
        for deferral in reports["predicate"].analysis.deferrals
        for record_id in deferral.record_ids
    }
    assert covered == {record.record_id for record in records}, covered


def deferral_ledger(results, records):
    """A batch the analyzer or the compiler refuses is recorded, not dropped.

    Deferral is the paper's answer to an unusable proposal, so it has to reach
    the ledger with its records attached. A run that quietly produced no
    checkpoints would be indistinguishable from a run that learned nothing.
    """

    record_ids = tuple(record.record_id for record in records)

    _, experiment = _lifecycle(results, model=StubModel(pair_defect="predicate"))
    checkpoints = experiment.run(records).checkpoints
    assert checkpoints
    assert all(
        item.status is CheckpointStatus.DEFERRED for item in checkpoints
    ), [item.status for item in checkpoints]
    assert all(item.artifact_id is None for item in checkpoints)
    assert set(record_ids) == {
        record_id for item in checkpoints for record_id in item.record_ids
    }

    # A specification that no artifact type can close is deferred one step later,
    # by the compiler, and lands in the same ledger with its specification named.
    _, experiment = _lifecycle(results, model=StubModel(close_completion=False))
    (unclosed,) = experiment.run(records).checkpoints
    assert unclosed.status is CheckpointStatus.DEFERRED, unclosed.reasons
    assert unclosed.specification_id == SPECIFICATION_ID
    assert any("completion:" in reason for reason in unclosed.reasons)

    # A model that answers with something other than JSON fails the batch whole,
    # because there is no cluster left to attribute the failure to.
    _, experiment = _lifecycle(results, model=lambda system, user: "not json")
    (broken,) = experiment.run(records).checkpoints
    assert broken.status is CheckpointStatus.REJECTED, broken.reasons
    assert broken.record_ids == record_ids
    assert any(
        reason.startswith("extraction_error:") for reason in broken.reasons
    ), broken.reasons


def compilation_ablations(records):
    """The heuristic compilation group changes which artifact type is built.

    Each policy is read from its Table 2 row rather than restated here, so a row
    wired to the wrong switch fails this section instead of passing quietly.
    """

    declared_skill = StubModel(declared_type="skill")
    built = {}
    for condition_id in (
        "full",
        "without_minimality_order",
        "direct_type_selection",
    ):
        report = _extract(
            records,
            model=declared_skill,
            compilation=condition(condition_id).compilation,
        )
        (result,) = report.results
        built[condition_id] = artifact_kind(result.artifact)
    assert built == {
        "full": ArtifactKind.RULE,
        "without_minimality_order": ArtifactKind.SUBAGENT,
        "direct_type_selection": ArtifactKind.SKILL,
    }, built

    # Dropping the boundary-closure check is the one ablation that admits an
    # artifact the reference condition refuses outright.
    unclosed = StubModel(close_completion=False)
    (deferred,) = _extract(records, model=unclosed).results
    assert isinstance(deferred, DeferredIntervention)
    assert "completion:" in deferred.reason, deferred.reason
    assert (
        tuple(attempt.artifact_type for attempt in deferred.attempts)
        == RUNTIME_MINIMALITY_ORDER
    )
    (admitted,) = _extract(
        records,
        model=unclosed,
        compilation=condition("without_boundary_closure_check").compilation,
    ).results
    assert isinstance(admitted, ArtifactCandidate)
    assert artifact_kind(admitted.artifact) is ArtifactKind.RULE


# The validation group keeps the candidate fixed and removes one check, so every
# section below pairs the reference verdict with the ablated one and takes its
# policy from the Table 2 row instead of restating the switch.
# This artifact fixes s-fail and breaks the two samples already solved.
REGRESSING_MODEL = StubModel(artifact_name=REGRESSING_NAME)


def replay_gate_ablation(results, records):
    """Without the replay gate a regression is recorded and admitted anyway."""

    _, experiment = _lifecycle(results, model=REGRESSING_MODEL)
    (rejected,) = experiment.run(records).checkpoints
    assert rejected.status is CheckpointStatus.REJECTED, rejected.reasons
    assert any(
        reason.startswith("preservation_regression:")
        for reason in rejected.reasons
    ), rejected.reasons

    _, experiment = _lifecycle(
        results,
        model=REGRESSING_MODEL,
        admission=condition("without_replay_gate").admission,
    )
    (ungated,) = experiment.run(records).checkpoints
    assert ungated.status is CheckpointStatus.ACTIVATED, ungated.reasons
    assert ungated.bypassed_checks == ("replay",)
    # The bypassed gate still ran and still recorded its verdict.
    assert ungated.suppressed_reasons
    assert all(
        reason.startswith("replay:") for reason in ungated.suppressed_reasons
    ), ungated.suppressed_reasons


def preservation_ablation(results, records):
    """Without preservation cases the same regression is never even executed."""

    _, experiment = _lifecycle(
        results,
        model=REGRESSING_MODEL,
        admission=condition("without_preservation_cases").admission,
    )
    (unpreserved,) = experiment.run(records).checkpoints
    assert unpreserved.status is CheckpointStatus.ACTIVATED, unpreserved.reasons
    assert unpreserved.bypassed_checks == ("preservation",)
    prefix = f"replay:{unpreserved.artifact_id}"
    assert unpreserved.replay_case_ids == (
        f"{prefix}:s-fail",
        f"{prefix}:s-hard",
        f"{prefix}:s-ok",
    )
    # The preservation case was withheld from execution, not merely ignored.
    assert unpreserved.replayed_case_ids == (
        f"{prefix}:s-fail",
        f"{prefix}:s-hard",
    ), unpreserved.replayed_case_ids


def contract_gate_ablation(results, records):
    """Without the contract gate an artifact its own runtime rejects is admitted.

    Only a subagent can close compilation and still break its own contract: the
    rule and skill probes are derived from the very fields they re-check, so they
    are self-consistent by construction. Compilation never reaches a subagent
    under the reference order either, so both runs pin the type with direct type
    selection and leave the contract gate as the one variable.
    """

    direct = condition("direct_type_selection").compilation
    leaky = StubModel(declared_type="subagent", undeclared_subagent_input=True)
    _, experiment = _lifecycle(results, model=leaky, compilation=direct)
    (refused,) = experiment.run(records).checkpoints
    assert refused.status is CheckpointStatus.REJECTED, refused.reasons
    assert any(
        reason.startswith("contract_failures:") for reason in refused.reasons
    ), refused.reasons

    _, experiment = _lifecycle(
        results,
        model=leaky,
        compilation=direct,
        admission=condition("without_contract_gate").admission,
    )
    (uncontracted,) = experiment.run(records).checkpoints
    assert uncontracted.status is CheckpointStatus.ACTIVATED, uncontracted.reasons
    assert uncontracted.bypassed_checks == ("contract",)
    assert all(
        reason.startswith("contract:")
        for reason in uncontracted.suppressed_reasons
    ), uncontracted.suppressed_reasons


def revision_batch(repository, artifact_id):
    """A revision inherits its predecessor's cases and re-answers them."""

    deployed = repository.active.bundle
    _, results = HARNESS.run({"deployed": deployed}, seeds=[0])
    assert _outcomes(results) == {
        "s-fail": True,
        "s-ok": True,
        "s-near": True,
        "s-hard": False,
    }, _outcomes(results)

    records = tuple(result.trajectory for result in results)
    _, experiment = _lifecycle(
        results,
        model=StubModel(artifact_name=REVISION_NAME),
        repository=repository,
    )
    (revision,) = experiment.run(records).checkpoints
    assert revision.status is CheckpointStatus.ACTIVATED, revision.reasons
    assert revision.artifact_id == artifact_id
    assert revision.artifact_version == 2
    assert revision.predecessor_version == 1

    prefix = f"replay:{artifact_id}"
    # The batch cited s-hard and one neighboring success, so s-ok is the only
    # predecessor case the revision did not re-derive on its own.
    assert revision.replay_case_ids == (
        f"{prefix}:s-hard",
        f"{prefix}:s-fail",
    ), revision.replay_case_ids
    assert revision.inherited_replay_case_ids == (f"{prefix}:s-ok",)
    assert revision.replayed_case_ids == (
        f"{prefix}:s-hard",
        f"{prefix}:s-fail",
        f"{prefix}:s-ok",
    ), revision.replayed_case_ids

    active = repository.active
    assert active.artifact(artifact_id).version == 2
    assert active.artifact_replay_case_ids[artifact_id] == (
        f"{prefix}:s-fail",
        f"{prefix}:s-hard",
        f"{prefix}:s-ok",
    ), active.artifact_replay_case_ids[artifact_id]
    assert _solves("s-hard", active.bundle)
    return active.bundle


def availability_masking(frozen_bundle, baseline_outcomes):
    """Masking a type is a retrieval decision over a repository left as built."""

    for condition_id in ("without_rule", "no_artifact"):
        masked_kinds = condition(condition_id).masked_kinds
        selector = ArtifactSelector(masked_kinds=masked_kinds)
        selection = selector.select(
            frozen_bundle,
            {"tool": "search", "result_count": 0},
        )
        assert selection.selected_names == [], condition_id
        assert selection.decisions[0]["reasons"] == ["type_masked"], condition_id

        harness = ExperimentHarness(DATASET, AGENT, EVALUATOR, CONVERTER, selector)
        _, results = harness.run({condition_id: frozen_bundle}, seeds=[0])
        # The control group is the identity the whole table rests on: masking every
        # type has to reproduce the run that had no repository at all.
        assert _outcomes(results) == baseline_outcomes, condition_id

    assert frozen_bundle.rules, "masking must not rebuild or empty the repository"


def conditions_table():
    """The 11 rows of Table 2 are data, and each one is distinguishable."""

    assert len(TABLE_2_CONDITIONS) == 11
    assert condition("full") is FULL_AUTOREFINE
    fingerprints = {item.fingerprint for item in TABLE_2_CONDITIONS}
    assert len(fingerprints) == len(TABLE_2_CONDITIONS)
    assert {
        item.condition_id for item in TABLE_2_CONDITIONS if item.masked_kinds
    } == {"without_rule", "without_skill", "without_subagent", "no_artifact"}
    # Which type each row masks cannot be checked by running this fixture, which
    # only ever builds a Rule: masking rules and masking everything produce the
    # same outcomes here. So the mapping is asserted where it is declared.
    assert {
        item.condition_id: item.masked_kinds
        for item in TABLE_2_CONDITIONS
        if item.masked_kinds
    } == {
        "without_rule": frozenset({ArtifactKind.RULE}),
        "without_skill": frozenset({ArtifactKind.SKILL}),
        "without_subagent": frozenset({ArtifactKind.SUBAGENT}),
        "no_artifact": frozenset(ArtifactKind),
    }
    assert all(
        item.reuses_reference_repository
        is (item.group is AblationGroup.ARTIFACT_AVAILABILITY)
        for item in TABLE_2_CONDITIONS
    )
    try:
        condition("ghost")
    except KeyError as error:
        assert "Unknown ablation condition" in str(error)
    else:
        raise AssertionError("an unknown condition was resolved")


def main() -> None:
    results = baseline_run()
    records = tuple(result.trajectory for result in results)
    # The repository threaded from here to revision_batch is the one the
    # reference condition built. The sections in between each build their own,
    # which is what lets a revision observe exactly one deployed state.
    repository, artifact_id = reference_batch(results, records)
    evidence_invariant(records)
    clustering_controller(records)
    deferral_ledger(results, records)
    compilation_ablations(records)
    replay_gate_ablation(results, records)
    preservation_ablation(results, records)
    contract_gate_ablation(results, records)
    frozen_bundle = revision_batch(repository, artifact_id)
    availability_masking(frozen_bundle, _outcomes(results))
    conditions_table()
    print("OK: extraction, both gates, revision, and every ablation seam hold")


if __name__ == "__main__":
    main()
