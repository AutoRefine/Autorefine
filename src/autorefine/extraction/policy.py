"""Compilation ablation switches for the boundary selection experiments.

Only the paper's *heuristic compilation* group belongs here. Artifact
availability is a mask over a frozen repository at selection time, not a
compilation switch, so it lives on ``ArtifactSelector`` instead: masking a type
here would rebuild a different repository and answer a question the paper never
asked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

from autorefine.artifacts.models import ArtifactKind

RUNTIME_MINIMALITY_ORDER = (
    ArtifactKind.RULE,
    ArtifactKind.SKILL,
    ArtifactKind.SUBAGENT,
)


class BoundarySelection(str, Enum):
    """How the compiler decides which artifact type to attempt."""

    FIRST_CLOSURE = "first_closure"
    WIDEST_FIRST = "widest_first"
    DIRECT_TYPE = "direct_type"


@dataclass(frozen=True)
class CompilationPolicy:
    """One compilation condition, shared by the analyzer and the compiler.

    ``enforce_closure`` covers the whole closure test of paper Eq.(2): the four
    field statuses, the required contract slots, and citation resolution. The
    paper defines closure as their conjunction, so they are one switch and not
    three.
    """

    selection: BoundarySelection = BoundarySelection.FIRST_CLOSURE
    enforce_closure: bool = True

    @property
    def requires_declared_type(self) -> bool:
        """Whether the analyzer must name the artifact type for every cluster."""

        return self.selection is BoundarySelection.DIRECT_TYPE

    def candidate_order(
        self,
        declared_artifact_type: ArtifactKind | None,
    ) -> tuple[ArtifactKind, ...]:
        """Return the attempt order, or an empty tuple when no type applies."""

        if self.selection is BoundarySelection.DIRECT_TYPE:
            if declared_artifact_type is None:
                return ()
            return (declared_artifact_type,)
        if self.selection is BoundarySelection.WIDEST_FIRST:
            # The paper's "w/o Minimality Order" row only states that runtime
            # minimality stops governing selection. Reversing the order is the
            # deterministic worst case of that removal: the widest owner that
            # closes wins, so every closure is charged the broadest runtime.
            return tuple(reversed(RUNTIME_MINIMALITY_ORDER))
        return RUNTIME_MINIMALITY_ORDER

    @property
    def fingerprint(self) -> str:
        """Stable identifier recorded in artifact provenance."""

        return json.dumps(
            {
                "selection": self.selection.value,
                "enforce_closure": self.enforce_closure,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


DEFAULT_COMPILATION_POLICY = CompilationPolicy()
