"""The ablation conditions of paper Table 2, as data rather than as code paths.

Each condition is a triple of settings, and the three groups deliberately reach
three different seams:

* artifact availability sets ``masked_kinds``, consumed by ``ArtifactSelector``
  at retrieval time over the repository the reference condition built. Nothing is
  recompiled, so every case is comparable to the reference case by case.
* heuristic compilation sets ``compilation``, consumed by the analyzer and the
  compiler. It necessarily rebuilds the repository, because it changes which
  artifacts exist at all.
* validation sets ``admission``, consumed by ``AdmissionService``. The candidates
  reaching admission are the reference candidates; only what survives differs.

Keeping the three in one object with one fingerprint is what makes a run
self-describing, but the object applies nothing on its own: a caller that wires
``masked_kinds`` into the compiler, or ``compilation`` into a frozen repository,
would answer a different question than the paper asked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum

from autorefine.artifacts.models import ArtifactKind
from autorefine.extraction.policy import (
    DEFAULT_COMPILATION_POLICY,
    BoundarySelection,
    CompilationPolicy,
)
from autorefine.validation.policy import DEFAULT_ADMISSION_POLICY, AdmissionPolicy


class AblationGroup(str, Enum):
    """The intervention target, which decides where a condition is applied."""

    REFERENCE = "reference"
    ARTIFACT_AVAILABILITY = "artifact_availability"
    HEURISTIC_COMPILATION = "heuristic_compilation"
    VALIDATION = "validation"


@dataclass(frozen=True)
class AblationCondition:
    condition_id: str
    group: AblationGroup
    label: str
    compilation: CompilationPolicy = DEFAULT_COMPILATION_POLICY
    admission: AdmissionPolicy = DEFAULT_ADMISSION_POLICY
    masked_kinds: frozenset[ArtifactKind] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "masked_kinds", frozenset(self.masked_kinds))
        if not self.condition_id.strip():
            raise ValueError("Condition ID must not be empty")
        if self.masked_kinds and self.group is not AblationGroup.ARTIFACT_AVAILABILITY:
            # Masking outside its own group would silently turn a compilation or
            # admission question into an availability one.
            raise ValueError(
                f"Condition {self.condition_id} masks artifact types outside the "
                "artifact availability group"
            )

    @property
    def reuses_reference_repository(self) -> bool:
        """Whether this condition runs against the reference repository as built.

        Only availability does. The paper masks types from a *frozen* repository,
        while both other groups change which artifacts are admitted and therefore
        need their own compilation run.
        """

        return self.group is AblationGroup.ARTIFACT_AVAILABILITY

    @property
    def fingerprint(self) -> str:
        """Stable identifier for the whole condition, recorded with its results."""

        return json.dumps(
            {
                "condition_id": self.condition_id,
                "group": self.group.value,
                "compilation": json.loads(self.compilation.fingerprint),
                "admission": json.loads(self.admission.fingerprint),
                "masked_kinds": sorted(kind.value for kind in self.masked_kinds),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


FULL_AUTOREFINE = AblationCondition(
    condition_id="full",
    group=AblationGroup.REFERENCE,
    label="Full AutoRefine",
)

TABLE_2_CONDITIONS: tuple[AblationCondition, ...] = (
    FULL_AUTOREFINE,
    AblationCondition(
        condition_id="without_rule",
        group=AblationGroup.ARTIFACT_AVAILABILITY,
        label="w/o Rule",
        masked_kinds=frozenset({ArtifactKind.RULE}),
    ),
    AblationCondition(
        condition_id="without_skill",
        group=AblationGroup.ARTIFACT_AVAILABILITY,
        label="w/o Skill",
        masked_kinds=frozenset({ArtifactKind.SKILL}),
    ),
    AblationCondition(
        condition_id="without_subagent",
        group=AblationGroup.ARTIFACT_AVAILABILITY,
        label="w/o Subagent",
        masked_kinds=frozenset({ArtifactKind.SUBAGENT}),
    ),
    AblationCondition(
        condition_id="no_artifact",
        group=AblationGroup.ARTIFACT_AVAILABILITY,
        label="No Artifact",
        # The control masks every type rather than running without a repository,
        # so the agent still sees the same task and prompt scaffolding.
        masked_kinds=frozenset(ArtifactKind),
    ),
    AblationCondition(
        condition_id="direct_type_selection",
        group=AblationGroup.HEURISTIC_COMPILATION,
        label="Direct Type Selection",
        compilation=CompilationPolicy(selection=BoundarySelection.DIRECT_TYPE),
    ),
    AblationCondition(
        condition_id="without_minimality_order",
        group=AblationGroup.HEURISTIC_COMPILATION,
        label="w/o Minimality Order",
        compilation=CompilationPolicy(selection=BoundarySelection.WIDEST_FIRST),
    ),
    AblationCondition(
        condition_id="without_boundary_closure_check",
        group=AblationGroup.HEURISTIC_COMPILATION,
        label="w/o Boundary-Closure Check",
        compilation=CompilationPolicy(enforce_closure=False),
    ),
    AblationCondition(
        condition_id="without_contract_gate",
        group=AblationGroup.VALIDATION,
        label="w/o Contract Gate",
        admission=AdmissionPolicy(contract_gate=False),
    ),
    AblationCondition(
        condition_id="without_replay_gate",
        group=AblationGroup.VALIDATION,
        label="w/o Replay Gate",
        admission=AdmissionPolicy(replay_gate=False),
    ),
    AblationCondition(
        condition_id="without_preservation_cases",
        group=AblationGroup.VALIDATION,
        label="w/o Preservation Cases",
        admission=AdmissionPolicy(require_preservation=False),
    ),
)

_BY_ID = {item.condition_id: item for item in TABLE_2_CONDITIONS}
if len(_BY_ID) != len(TABLE_2_CONDITIONS):
    raise RuntimeError("Table 2 condition IDs must be unique")


def condition(condition_id: str) -> AblationCondition:
    """Look one condition up by ID, refusing an unknown name."""

    try:
        return _BY_ID[condition_id]
    except KeyError:
        raise KeyError(
            f"Unknown ablation condition: {condition_id}. Known conditions: "
            + ", ".join(sorted(_BY_ID))
        ) from None
