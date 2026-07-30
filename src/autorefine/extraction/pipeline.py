"""Orchestrate trajectory analysis and boundary compilation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from autorefine.artifacts.models import Artifact

from .analyzer import TrajectoryAnalyzer
from .compiler import BoundaryCompiler
from .models import (
    ExtractionReport,
    InterventionSpecification,
    TrajectoryRecord,
)


class ExtractionPipeline:
    def __init__(
        self,
        compiler: BoundaryCompiler,
        analyzer: TrajectoryAnalyzer | None = None,
    ) -> None:
        self._compiler = compiler
        self._analyzer = analyzer

    def run(
        self,
        records: Iterable[TrajectoryRecord],
        active_artifacts: Sequence[Artifact] = (),
    ) -> ExtractionReport:
        if self._analyzer is None:
            raise RuntimeError("This pipeline has no trajectory analyzer")
        try:
            analysis = self._analyzer.analyze_report(
                tuple(records),
                active_artifacts,
            )
        except (KeyError, TypeError, ValueError) as error:
            return ExtractionReport(
                specifications=(),
                results=(),
                analyzer_error=str(error),
            )
        except Exception as error:  # noqa: BLE001
            # A transport failure in the injected text model must land in the
            # ledger the same way an unusable response does, not abort the run.
            return ExtractionReport(
                specifications=(),
                results=(),
                analyzer_error=f"{type(error).__name__}: {error}",
            )
        # Deferred clusters travel alongside compiled results so that one
        # unusable cluster no longer discards the rest of the batch.
        report = self.compile(analysis.specifications)
        return ExtractionReport(
            specifications=report.specifications,
            results=report.results,
            analysis=analysis,
        )

    def compile(
        self,
        specifications: Iterable[InterventionSpecification],
    ) -> ExtractionReport:
        specification_tuple = tuple(specifications)
        return ExtractionReport(
            specifications=specification_tuple,
            results=tuple(
                self._compiler.compile(specification)
                for specification in specification_tuple
            ),
        )
