"""Apply safe source-to-source column-pruning rewrites."""

from __future__ import annotations

import ast
import copy
import csv
from dataclasses import dataclass, field
from pathlib import Path

from .analysis import AnalysisResult
from .ir import IRProgram, OperationKind


@dataclass(frozen=True)
class RewriteChange:
    """A read_csv column-pruning change made to the script."""

    lineno: int
    source_csv: str
    columns_removed: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class RewriteResult:
    """Rewritten source and a list of changes, if any."""

    source: str
    changed: bool
    reason: str | None = None
    changes: tuple[RewriteChange, ...] = field(default_factory=tuple)


class _RewriteUncertain(Exception):
    """A condition where source must be preserved exactly."""


def rewrite_source(
    original_source: str,
    program: IRProgram,
    analysis: AnalysisResult,
    base_dir: str | Path | None = None,
) -> RewriteResult:
    """Prune safe read_csv columns using a copied AST.

    Unsupported or uncertain programs and scripts with no applicable pruning
    are returned byte-for-byte as supplied by the caller.
    """
    if not program.supported:
        return RewriteResult(
            original_source,
            False,
            program.unsupported_reason or "Frontend marked the program unsupported.",
        )
    if not analysis.supported:
        return RewriteResult(
            original_source,
            False,
            analysis.unsupported_reason or "Analysis marked the program unsupported.",
        )

    usages = analysis.read_csv_usage
    if not usages:
        return RewriteResult(original_source, False, "No read_csv operations were analyzed.")

    csv_base_dir = Path.cwd() if base_dir is None else Path(base_dir)
    original_tree = ast.parse(original_source, mode="exec")
    edited_tree = copy.deepcopy(original_tree)
    calls_by_location: dict[tuple[int, int], ast.Call] = {}
    for node in ast.walk(edited_tree):
        if isinstance(node, ast.Call) and _is_read_csv_call(node):
            location = (getattr(node, "lineno", -1), getattr(node, "col_offset", -1))
            if location in calls_by_location:
                return RewriteResult(original_source, False, "Ambiguous read_csv source location.")
            calls_by_location[location] = node

    changes: list[RewriteChange] = []
    try:
        for usage in usages:
            if not usage.pruning_safe:
                continue
            if usage.unused:
                continue
            if usage.needed_columns is None:
                raise _RewriteUncertain("Analysis did not provide a known needed-column set.")
            if not usage.needed_columns:
                raise _RewriteUncertain("Pruning to an empty column set is unsafe.")
            if usage.operation_index < 0 or usage.operation_index >= len(program.operations):
                raise _RewriteUncertain("Analysis refers to a missing IR operation.")
            operation = program.operations[usage.operation_index]
            if operation.kind != OperationKind.READ_CSV or not isinstance(operation.node, ast.Call):
                raise _RewriteUncertain("Analysis does not point to a read_csv AST call.")

            location = (
                getattr(operation.node, "lineno", -1),
                getattr(operation.node, "col_offset", -1),
            )
            call = calls_by_location.get(location)
            if call is None or _read_csv_path(call) != usage.source_csv:
                raise _RewriteUncertain("Could not match an analyzed read_csv to source.")

            header = _read_csv_header(usage.source_csv, csv_base_dir)
            if header is None:
                raise _RewriteUncertain(
                    f"Could not read the CSV header for {usage.source_csv!r}."
                )
            if not usage.needed_columns.issubset(header):
                raise _RewriteUncertain(
                    f"Needed columns do not match the header for {usage.source_csv!r}."
                )

            usecols_keywords = [
                keyword for keyword in call.keywords if keyword.arg == "usecols"
            ]
            if len(usecols_keywords) > 1:
                raise _RewriteUncertain("Duplicate usecols arguments are ambiguous.")
            if usecols_keywords:
                current_columns = _literal_column_list(usecols_keywords[0].value)
                if current_columns is None:
                    raise _RewriteUncertain("Existing usecols is not a literal column list.")
                if not set(current_columns).issubset(header):
                    raise _RewriteUncertain("Existing usecols contains columns not in the CSV.")
            else:
                current_columns = header

            current_set = set(current_columns)
            if not usage.needed_columns.issubset(current_set):
                raise _RewriteUncertain("Needed columns are absent from the existing usecols.")

            target_columns = tuple(
                column for column in header
                if column in usage.needed_columns
            )
            removed = tuple(
                column for column in header
                if column in current_set and column not in usage.needed_columns
            )
            if not removed:
                continue

            usecols_value = ast.List(
                elts=[ast.Constant(value=column) for column in target_columns],
                ctx=ast.Load(),
            )
            if usecols_keywords:
                usecols_keywords[0].value = usecols_value
            else:
                call.keywords.append(ast.keyword(arg="usecols", value=usecols_value))

            changes.append(
                RewriteChange(
                    lineno=operation.lineno or getattr(call, "lineno", 1),
                    source_csv=usage.source_csv or "",
                    columns_removed=removed,
                    reason="Columns are not live downstream.",
                )
            )
    except _RewriteUncertain as error:
        return RewriteResult(original_source, False, str(error))

    if not changes:
        return RewriteResult(
            original_source,
            False,
            "No safe read_csv column pruning was applicable.",
        )

    ast.fix_missing_locations(edited_tree)
    rewritten = ast.unparse(edited_tree)
    if original_source.endswith(("\n", "\r")):
        rewritten += "\n"
    if rewritten == original_source:
        return RewriteResult(
            original_source,
            False,
            "AST unparse produced no source change.",
        )
    return RewriteResult(rewritten, True, changes=tuple(changes))


def _is_read_csv_call(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "read_csv"
    ) or isinstance(call.func, ast.Name)


def _read_csv_path(call: ast.Call) -> str | None:
    path_node: ast.expr | None = call.args[0] if call.args else None
    if path_node is None:
        path_node = next(
            (
                keyword.value
                for keyword in call.keywords
                if keyword.arg == "filepath_or_buffer"
            ),
            None,
        )
    if not isinstance(path_node, ast.Constant) or not isinstance(path_node.value, str):
        return None
    return path_node.value


def _literal_column_list(node: ast.expr) -> tuple[str, ...] | None:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return None
    if not all(
        isinstance(item, ast.Constant) and isinstance(item.value, str)
        for item in node.elts
    ):
        return None
    return tuple(item.value for item in node.elts)


def _read_csv_header(
    source_csv: str | None,
    base_dir: Path,
) -> tuple[str, ...] | None:
    if source_csv is None:
        return None
    path = Path(source_csv)
    csv_path = path if path.is_absolute() else base_dir / path
    if not csv_path.is_file():
        return None
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), None)
    except (OSError, UnicodeError, csv.Error):
        return None
    if not header or len(set(header)) != len(header):
        return None
    return tuple(header)
