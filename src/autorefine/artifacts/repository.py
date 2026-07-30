"""Artifact selection and immutable experiment snapshots."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from .models import Artifact, ArtifactBundle, ArtifactKind, freeze_json_value


class ActivationMatcher(Protocol):
    def matches(
        self,
        activation: Mapping[str, Any],
        features: Mapping[str, Any],
    ) -> tuple[bool, Sequence[str]]:
        """Evaluate whether an artifact applies to observable features."""


class PredicateActivationMatcher:
    """Evaluate a small declarative predicate language."""

    def matches(
        self,
        activation: Mapping[str, Any],
        features: Mapping[str, Any],
    ) -> tuple[bool, Sequence[str]]:
        if not activation:
            return True, ("always",)
        allowed_fields = {"always", "all", "any", "not"}
        unknown_fields = set(activation) - allowed_fields
        if unknown_fields:
            raise ValueError(
                "Unknown activation fields: "
                + ", ".join(sorted(unknown_fields))
            )
        if "always" in activation:
            if set(activation) != {"always"}:
                raise ValueError(
                    "always cannot be combined with other activation fields"
                )
            always = activation["always"]
            if not isinstance(always, bool):
                raise TypeError("Activation always must be a boolean")
            return always, (f"always:{always}",)
        results = []
        for mode in ("all", "any"):
            predicates = activation.get(mode)
            if predicates is None:
                continue
            if not isinstance(predicates, list):
                raise TypeError(f"Activation {mode} must be a list")
            if not predicates:
                raise ValueError(f"Activation {mode} must not be empty")
            evaluations = [
                self._evaluate(predicate, features) for predicate in predicates
            ]
            matched = all(evaluations) if mode == "all" else any(evaluations)
            results.append((matched, f"{mode}:{matched}"))
        negated = activation.get("not")
        if negated is not None:
            matched = not self._evaluate(negated, features)
            results.append((matched, f"not:{matched}"))
        if not results:
            raise ValueError("Activation must use always, all, any, or not")
        matched = all(result for result, _ in results)
        return matched, tuple(reason for _, reason in results)

    @staticmethod
    def _evaluate(
        predicate: Mapping[str, Any],
        features: Mapping[str, Any],
    ) -> bool:
        if not isinstance(predicate, Mapping):
            raise TypeError("Activation predicates must be mappings")
        field = str(predicate.get("field", ""))
        if not field:
            raise ValueError("Activation predicate requires a field")
        operation = str(predicate.get("op", "eq"))
        if field not in features:
            return False
        actual = features[field]
        expected = predicate.get("value")
        operations = {
            "eq": lambda: actual == expected,
            "ne": lambda: actual != expected,
            "gt": lambda: actual > expected,
            "gte": lambda: actual >= expected,
            "lt": lambda: actual < expected,
            "lte": lambda: actual <= expected,
            "in": lambda: actual in expected,
            "contains": lambda: expected in actual,
        }
        if operation not in operations:
            raise ValueError(f"Unknown activation operation: {operation}")
        try:
            return bool(operations[operation]())
        except TypeError:
            return False


def predicate_fields(activation: Mapping[str, Any]) -> frozenset[str]:
    """Collect every observable field a declarative predicate reads."""

    fields: set[str] = set()
    for mode in ("all", "any"):
        predicates = activation.get(mode)
        if predicates is None:
            continue
        if not isinstance(predicates, (list, tuple)):
            raise TypeError(f"Activation {mode} must be a list")
        fields.update(_predicate_field(predicate) for predicate in predicates)
    negated = activation.get("not")
    if negated is not None:
        fields.add(_predicate_field(negated))
    return frozenset(field_name for field_name in fields if field_name)


def _predicate_field(predicate: Any) -> str:
    if not isinstance(predicate, Mapping):
        raise TypeError("Activation predicates must be mappings")
    return str(predicate.get("field", ""))


def unfalsifiable_predicates(activation: Mapping[str, Any]) -> tuple[str, ...]:
    """Report predicates for which no counterfactual observation exists.

    A predicate is only a usable guard if the declared value admits both a
    satisfying and a violating observation. Ordering operations therefore need
    a numeric value, and membership operations need a non-empty operand.
    """

    reports: list[str] = []
    for mode in ("all", "any"):
        predicates = activation.get(mode)
        if predicates is None:
            continue
        if not isinstance(predicates, (list, tuple)):
            raise TypeError(f"Activation {mode} must be a list")
        reports.extend(
            report
            for index, predicate in enumerate(predicates)
            if (report := _unfalsifiable_reason(predicate, f"{mode}[{index}]"))
        )
    negated = activation.get("not")
    if negated is not None and (report := _unfalsifiable_reason(negated, "not")):
        reports.append(report)
    return tuple(reports)


def _unfalsifiable_reason(predicate: Any, label: str) -> str:
    if not isinstance(predicate, Mapping):
        raise TypeError("Activation predicates must be mappings")
    operation = str(predicate.get("op", "eq"))
    value = predicate.get("value")
    if operation in {"gt", "gte", "lt", "lte"} and (
        isinstance(value, bool) or not isinstance(value, (int, float))
    ):
        return f"{label}: {operation} requires a numeric value"
    if operation == "in" and (
        not isinstance(value, (list, tuple, str)) or not value
    ):
        return f"{label}: in requires a non-empty collection value"
    if operation == "contains" and (
        isinstance(value, str) and not value
    ):
        return f"{label}: contains requires a non-empty value"
    return ""


@dataclass(frozen=True)
class ArtifactSelection:
    bundle: ArtifactBundle
    decisions: tuple[Mapping[str, Any], ...]

    @property
    def selected_names(self) -> list[str]:
        return [artifact.name for artifact in self.bundle.all_artifacts]


class ArtifactSelector:
    """Retrieve the artifacts a frozen repository offers for one task.

    ``masked_kinds`` withholds whole artifact types at retrieval time, which is
    how the paper's artifact-availability conditions intervene: the repository
    itself is never rebuilt, so a masked run stays comparable case by case.
    """

    def __init__(
        self,
        activation_matcher: ActivationMatcher | None = None,
        masked_kinds: frozenset[ArtifactKind] | None = None,
    ) -> None:
        self._matcher = activation_matcher or PredicateActivationMatcher()
        self._masked_kinds = frozenset(masked_kinds or ())

    def select(
        self,
        bundle: ArtifactBundle,
        features: Mapping[str, Any],
    ) -> ArtifactSelection:
        decisions: list[Mapping[str, Any]] = []

        def selected(artifact: Artifact, kind: str) -> bool:
            if ArtifactKind(kind) in self._masked_kinds:
                decisions.append(
                    {
                        "artifact_id": artifact.artifact_id,
                        "name": artifact.name,
                        "artifact_type": kind,
                        "selected": False,
                        "reasons": ["type_masked"],
                    }
                )
                return False
            matched, reasons = self._matcher.matches(
                artifact.activation,
                features,
            )
            decisions.append(
                {
                    "artifact_id": artifact.artifact_id,
                    "name": artifact.name,
                    "artifact_type": kind,
                    "selected": matched,
                    "reasons": list(reasons),
                }
            )
            return matched

        return ArtifactSelection(
            bundle=ArtifactBundle(
                rules=tuple(item for item in bundle.rules if selected(item, "rule")),
                skills=tuple(item for item in bundle.skills if selected(item, "skill")),
                subagents=tuple(
                    item for item in bundle.subagents if selected(item, "subagent")
                ),
                schema_version=bundle.schema_version,
                metadata=bundle.metadata,
            ),
            decisions=tuple(decisions),
        )


@dataclass(frozen=True)
class RepositorySnapshot:
    snapshot_id: str
    parent_snapshot_id: str | None
    bundle: ArtifactBundle
    admitted_candidate_ids: tuple[str, ...] = ()
    latest_replay_case_ids: tuple[str, ...] = ()
    """Cases replayed for the activation that produced this snapshot only.

    Named apart from the two cumulative maps below, which retain every case the
    whole repository has ever answered to.
    """

    replay_case_bindings: Mapping[str, Mapping[str, Any]] = field(
        default_factory=dict
    )
    artifact_replay_case_ids: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "admitted_candidate_ids",
            tuple(self.admitted_candidate_ids),
        )
        object.__setattr__(
            self,
            "latest_replay_case_ids",
            tuple(self.latest_replay_case_ids),
        )
        object.__setattr__(
            self,
            "replay_case_bindings",
            freeze_json_value(self.replay_case_bindings),
        )
        object.__setattr__(
            self,
            "artifact_replay_case_ids",
            freeze_json_value(
                {
                    artifact_id: tuple(case_ids)
                    for artifact_id, case_ids in self.artifact_replay_case_ids.items()
                }
            ),
        )

    def artifact(self, artifact_id: str) -> Artifact | None:
        return find_artifact(self.bundle, artifact_id)

    def inherited_replay_bindings(
        self,
        artifact_id: str,
    ) -> dict[str, Mapping[str, Any]]:
        """Return every replay case this artifact has accumulated so far.

        Raw bindings rather than replay cases, so this package stays unaware of
        the validation types that consume them.
        """

        return {
            case_id: self.replay_case_bindings[case_id]
            for case_id in self.artifact_replay_case_ids.get(artifact_id, ())
            if case_id in self.replay_case_bindings
        }


@dataclass(frozen=True)
class StagedRepository:
    stage_id: str
    parent_snapshot_id: str
    candidate_id: str
    bundle: ArtifactBundle
    artifact: Artifact


class ArtifactRepository:
    """Maintain one active snapshot and explicit staged candidates."""

    def __init__(self, initial_bundle: ArtifactBundle | None = None) -> None:
        bundle = initial_bundle or ArtifactBundle()
        self._active = RepositorySnapshot(
            snapshot_id=_snapshot_id(parent_snapshot_id=None, bundle=bundle),
            parent_snapshot_id=None,
            bundle=bundle,
        )

    @property
    def active(self) -> RepositorySnapshot:
        return self._active

    def stage(
        self,
        candidate_id: str,
        artifact: Artifact,
    ) -> StagedRepository:
        """Stage one artifact, numbering it against whatever is active now.

        The repository is the only authority on how many versions an artifact
        already has, so resolving the version here keeps compilation a pure
        function of its inputs and leaves no window in which the active snapshot
        could move between numbering and staging.
        """

        predecessor = find_artifact(self._active.bundle, artifact.artifact_id)
        versioned = (
            artifact
            if predecessor is None
            else replace(artifact, version=predecessor.version + 1)
        )
        if predecessor is None and versioned.version != 1:
            raise ValueError("New artifacts must start at version 1")
        staged_bundle = self._active.bundle.with_artifact(versioned)
        source = (
            f"{self._active.snapshot_id}:{candidate_id}:"
            f"{versioned.artifact_id}:{versioned.version}"
        )
        return StagedRepository(
            stage_id=hashlib.sha256(source.encode()).hexdigest()[:16],
            parent_snapshot_id=self._active.snapshot_id,
            candidate_id=candidate_id,
            bundle=staged_bundle,
            artifact=versioned,
        )

    def activate(
        self,
        staged: StagedRepository,
        replay_case_ids: Sequence[str],
        replay_case_bindings: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> RepositorySnapshot:
        if staged.parent_snapshot_id != self._active.snapshot_id:
            raise RuntimeError("Staged repository is based on a stale snapshot")
        bindings = {
            **self._active.replay_case_bindings,
            **dict(replay_case_bindings or {}),
        }
        artifact_case_ids = {
            **self._active.artifact_replay_case_ids,
            # An artifact retains the cases its earlier versions induced, so a
            # later revision is still answerable to evidence it never cited.
            staged.artifact.artifact_id: tuple(
                sorted(
                    {
                        *self._active.artifact_replay_case_ids.get(
                            staged.artifact.artifact_id,
                            (),
                        ),
                        *replay_case_ids,
                    }
                )
            ),
        }
        candidate_ids = (
            *self._active.admitted_candidate_ids,
            staged.candidate_id,
        )
        case_ids = tuple(sorted(set(replay_case_ids)))
        snapshot = RepositorySnapshot(
            snapshot_id=_snapshot_id(
                parent_snapshot_id=self._active.snapshot_id,
                bundle=staged.bundle,
                admitted_candidate_ids=candidate_ids,
                latest_replay_case_ids=case_ids,
                replay_case_bindings=bindings,
                artifact_replay_case_ids=artifact_case_ids,
            ),
            parent_snapshot_id=self._active.snapshot_id,
            bundle=staged.bundle,
            admitted_candidate_ids=candidate_ids,
            latest_replay_case_ids=case_ids,
            replay_case_bindings=bindings,
            artifact_replay_case_ids=artifact_case_ids,
        )
        self._active = snapshot
        return snapshot


def find_artifact(bundle: ArtifactBundle, artifact_id: str) -> Artifact | None:
    return next(
        (item for item in bundle.all_artifacts if item.artifact_id == artifact_id),
        None,
    )


def _snapshot_id(
    *,
    parent_snapshot_id: str | None,
    bundle: ArtifactBundle,
    admitted_candidate_ids: tuple[str, ...] = (),
    latest_replay_case_ids: tuple[str, ...] = (),
    replay_case_bindings: Mapping[str, Mapping[str, Any]] | None = None,
    artifact_replay_case_ids: Mapping[str, tuple[str, ...]] | None = None,
) -> str:
    """Digest everything the snapshot records, not just the artifacts it holds.

    Two snapshots that hold the same bundle but answer to different replay cases
    are different repository states, and a content-addressed ID that ignored the
    difference would let one stand in for the other.
    """

    payload = {
        "parent": parent_snapshot_id,
        "bundle": bundle.to_dict(),
        "admitted_candidate_ids": list(admitted_candidate_ids),
        "latest_replay_case_ids": list(latest_replay_case_ids),
        "replay_case_bindings": dict(replay_case_bindings or {}),
        "artifact_replay_case_ids": {
            artifact_id: list(case_ids)
            for artifact_id, case_ids in (artifact_replay_case_ids or {}).items()
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]
