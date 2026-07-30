"""Serializable records for lifecycle experiment runs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from autorefine.extraction.models import LifecycleState


class CheckpointStatus(str, Enum):
    """Terminal outcome of one specification in a lifecycle run."""

    DEFERRED = LifecycleState.DEFERRED.value
    REJECTED = LifecycleState.REJECTED.value
    ACTIVATED = LifecycleState.ACTIVE.value


@dataclass(frozen=True)
class LifecycleCheckpoint:
    """A durable, JSON-ready audit record for one lifecycle outcome."""

    status: CheckpointStatus
    specification_id: str | None
    candidate_id: str | None
    artifact_id: str | None
    record_ids: tuple[str, ...]
    reasons: tuple[str, ...] = ()
    contract_case_ids: tuple[str, ...] = ()
    replay_case_ids: tuple[str, ...] = ()
    replayed_case_ids: tuple[str, ...] = ()
    """The cases replay actually executed, after the policy withheld any.

    Recorded next to the proposed set because an ablation that drops a whole role
    leaves no trace in the case IDs alone: the ledger keeps role information only
    for the candidate's own bindings, so which inherited cases were withheld is
    not otherwise recoverable from a serialized checkpoint.
    """

    contract_case_bindings: tuple[Mapping[str, Any], ...] = ()
    replay_case_bindings: tuple[Mapping[str, Any], ...] = ()
    snapshot_id: str | None = None
    bypassed_checks: tuple[str, ...] = ()
    suppressed_reasons: tuple[str, ...] = ()
    policy_fingerprint: str = ""
    artifact_version: int | None = None
    predecessor_version: int | None = None
    inherited_replay_case_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "record_ids", tuple(self.record_ids))
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(self, "contract_case_ids", tuple(self.contract_case_ids))
        object.__setattr__(self, "replay_case_ids", tuple(self.replay_case_ids))
        object.__setattr__(self, "replayed_case_ids", tuple(self.replayed_case_ids))
        object.__setattr__(self, "bypassed_checks", tuple(self.bypassed_checks))
        object.__setattr__(self, "suppressed_reasons", tuple(self.suppressed_reasons))
        object.__setattr__(
            self, "contract_case_bindings", tuple(self.contract_case_bindings)
        )
        object.__setattr__(
            self, "replay_case_bindings", tuple(self.replay_case_bindings)
        )
        object.__setattr__(
            self,
            "inherited_replay_case_ids",
            tuple(self.inherited_replay_case_ids),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation without runtime objects."""

        return {
            "status": self.status.value,
            "specification_id": self.specification_id,
            "candidate_id": self.candidate_id,
            "artifact_id": self.artifact_id,
            "record_ids": list(self.record_ids),
            "reasons": list(self.reasons),
            "contract_case_ids": list(self.contract_case_ids),
            "replay_case_ids": list(self.replay_case_ids),
            "replayed_case_ids": list(self.replayed_case_ids),
            "contract_case_bindings": [
                dict(item) for item in self.contract_case_bindings
            ],
            "replay_case_bindings": [
                dict(item) for item in self.replay_case_bindings
            ],
            "snapshot_id": self.snapshot_id,
            "bypassed_checks": list(self.bypassed_checks),
            "suppressed_reasons": list(self.suppressed_reasons),
            "policy_fingerprint": self.policy_fingerprint,
            "artifact_version": self.artifact_version,
            "predecessor_version": self.predecessor_version,
            "inherited_replay_case_ids": list(self.inherited_replay_case_ids),
        }


@dataclass(frozen=True)
class LifecycleRun:
    """The complete result of processing a fixed set of trajectory records."""

    checkpoints: tuple[LifecycleCheckpoint, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))

    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {"checkpoints": [item.to_dict() for item in self.checkpoints]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
