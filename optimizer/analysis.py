"""Column-liveness analysis for the pandas pipeline IR."""

from __future__ import annotations

from dataclasses import dataclass, field

from .ir import IRProgram


@dataclass
class LivenessResult:
    """Column liveness information for each IR operation.

    live_in: Columns needed before each operation.
    live_out: Columns needed after each operation.
    """

    live_in: list[frozenset[str]] = field(default_factory=list)
    live_out: list[frozenset[str]] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """Analysis output consumed by the rewrite phase."""

    liveness: LivenessResult
    used_columns_by_dataframe: dict[str, frozenset[str]]


def analyze_columns(program: IRProgram) -> AnalysisResult:
    """Compute backward column liveness and used-column sets."""
    raise NotImplementedError("Analysis setup step only")

