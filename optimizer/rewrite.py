"""Rewrite a source script from analysis and IR information."""

from __future__ import annotations

from dataclasses import dataclass

from .analysis import AnalysisResult
from .ir import IRProgram


@dataclass(frozen=True)
class RewriteResult:
    """Result of the rewrite phase."""

    source: str
    changed: bool
    reason: str | None = None


def rewrite_source(
    original_source: str,
    program: IRProgram,
    analysis: AnalysisResult,
) -> RewriteResult:
    """Return rewritten source, or original source unchanged when unsafe."""
    raise NotImplementedError("Rewrite setup step only")

