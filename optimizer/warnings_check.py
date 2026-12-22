"""Find potentially slow pandas patterns without rewriting source."""

from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class SlowPatternWarning:
    """A potential performance issue and a suggested alternative."""

    lineno: int
    pattern: str
    message: str
    suggestion: str


def check_slow_patterns(source: str) -> list[SlowPatternWarning]:
    """Report each .iterrows() call, including calls inside unsupported syntax."""
    tree = ast.parse(source, mode="exec")
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "iterrows"
    ]
    calls.sort(
        key=lambda node: (
            getattr(node, "lineno", 0),
            getattr(node, "col_offset", 0),
        )
    )
    return [
        SlowPatternWarning(
            lineno=getattr(call, "lineno", 1),
            pattern=".iterrows()",
            message=".iterrows() performs row iteration in Python and can be slow.",
            suggestion=(
                "Prefer vectorized pandas operations; if row-wise iteration is "
                "unavoidable, consider .itertuples() instead."
            ),
        )
        for call in calls
    ]
