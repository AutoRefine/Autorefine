"""Export admitted candidates as a portable artifact bundle."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from autorefine.artifacts.models import (
    ArtifactBundle,
    RuleArtifact,
    SkillArtifact,
    SubagentArtifact,
)

from .models import ArtifactCandidate, LifecycleState


def freeze_candidates(
    candidates: Iterable[ArtifactCandidate],
    metadata: Mapping[str, Any] | None = None,
) -> ArtifactBundle:
    candidate_tuple = tuple(candidates)
    inactive = [
        candidate.candidate_id
        for candidate in candidate_tuple
        if candidate.lifecycle_state is not LifecycleState.ACTIVE
    ]
    if inactive:
        raise ValueError("Only active candidates can be frozen: " + ", ".join(inactive))
    return ArtifactBundle(
        rules=tuple(
            candidate.artifact
            for candidate in candidate_tuple
            if isinstance(candidate.artifact, RuleArtifact)
        ),
        skills=tuple(
            candidate.artifact
            for candidate in candidate_tuple
            if isinstance(candidate.artifact, SkillArtifact)
        ),
        subagents=tuple(
            candidate.artifact
            for candidate in candidate_tuple
            if isinstance(candidate.artifact, SubagentArtifact)
        ),
        metadata=dict(metadata or {}),
    )
