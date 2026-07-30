"""Evidence analysis and artifact compilation."""

from .analyzer import (
    StructuredTrajectoryAnalyzer,
    TextModel,
    TrajectoryAnalyzer,
    parse_cluster_proposal,
)
from .clustering import (
    ClusterProposal,
    CompatibilityJudgment,
    ProposedCluster,
    RecordDescriptor,
    review_clusters,
)
from .compiler import BoundaryCompiler, evaluate_closure
from .freezer import freeze_candidates
from .generator import CandidateGenerator, StructuredCandidateGenerator
from .models import (
    AnalysisDeferral,
    AnalysisReport,
    ArtifactCandidate,
    BoundaryCoverage,
    BoundaryProposal,
    ClosureCheck,
    ClosureDimension,
    ClosureReport,
    CompilationAttempt,
    CompilationResult,
    DeferredIntervention,
    EvidenceRole,
    EvidenceSpan,
    ExtractionReport,
    InterventionSpecification,
    LifecycleState,
    NegativeBoundary,
    RecordOutcome,
    StateRequirement,
    TrajectoryRecord,
)
from .pipeline import ExtractionPipeline
from .policy import (
    RUNTIME_MINIMALITY_ORDER,
    BoundarySelection,
    CompilationPolicy,
)

__all__ = [
    "RUNTIME_MINIMALITY_ORDER",
    "AnalysisDeferral",
    "AnalysisReport",
    "ArtifactCandidate",
    "BoundaryCompiler",
    "BoundaryCoverage",
    "BoundaryProposal",
    "BoundarySelection",
    "CandidateGenerator",
    "ClosureCheck",
    "ClosureDimension",
    "ClosureReport",
    "ClusterProposal",
    "CompatibilityJudgment",
    "CompilationAttempt",
    "CompilationPolicy",
    "CompilationResult",
    "DeferredIntervention",
    "EvidenceRole",
    "EvidenceSpan",
    "ExtractionPipeline",
    "ExtractionReport",
    "InterventionSpecification",
    "LifecycleState",
    "NegativeBoundary",
    "ProposedCluster",
    "RecordDescriptor",
    "RecordOutcome",
    "StateRequirement",
    "StructuredCandidateGenerator",
    "StructuredTrajectoryAnalyzer",
    "TextModel",
    "TrajectoryAnalyzer",
    "TrajectoryRecord",
    "evaluate_closure",
    "freeze_candidates",
    "parse_cluster_proposal",
    "review_clusters",
]
