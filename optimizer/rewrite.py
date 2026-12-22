"""Apply safe source-to-source pandas pipeline rewrites."""

from __future__ import annotations

import ast
import copy
import csv
from dataclasses import dataclass, field
from pathlib import Path

from .analysis import AnalysisResult, analyze_columns
from .frontend import parse_source
from .ir import IRProgram, IROperation, OperationKind, build_ir


@dataclass(frozen=True)
class RewriteChange:
    """One filter-pushdown, dead-code, or CSV-pruning change."""

    lineno: int
    source_csv: str | None
    reason: str
    columns_removed: tuple[str, ...] = ()
    action: str = "column_pruning"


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
    """Push safe filters, remove dead DataFrames, and prune safe CSV columns."""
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

    csv_base_dir = Path.cwd() if base_dir is None else Path(base_dir)
    edited_tree = copy.deepcopy(ast.parse(original_source, mode="exec"))
    changes = _pushdown_filters(edited_tree, program)
    working_source = original_source

    if changes:
        candidate_source = _ast_to_source(edited_tree, original_source)
        try:
            reparsed = parse_source(candidate_source, base_dir=csv_base_dir)
        except SyntaxError as error:
            return RewriteResult(
                original_source,
                False,
                f"Filter movement produced invalid syntax: {error}",
            )
        if not reparsed.supported:
            return RewriteResult(
                original_source,
                False,
                reparsed.unsupported_reason or "Filter movement is unsupported.",
            )
        program = build_ir(reparsed)
        analysis = analyze_columns(program)
        if not program.supported or not analysis.supported:
            return RewriteResult(
                original_source,
                False,
                program.unsupported_reason
                or analysis.unsupported_reason
                or "Could not reanalyze the moved filter.",
            )
        edited_tree = copy.deepcopy(reparsed.tree)
        working_source = candidate_source

    try:
        (
            working_source,
            dead_code_changes,
            program,
            analysis,
        ) = _eliminate_dead_assignments(working_source, csv_base_dir)
    except _RewriteUncertain as error:
        return RewriteResult(original_source, False, str(error))
    changes.extend(dead_code_changes)
    edited_tree = copy.deepcopy(ast.parse(working_source, mode="exec"))

    try:
        changes.extend(
            _prune_read_csv_columns(
                edited_tree,
                program,
                analysis,
                csv_base_dir,
            )
        )
    except _RewriteUncertain as error:
        return RewriteResult(original_source, False, str(error))

    if not changes:
        return RewriteResult(
            original_source,
            False,
            "No safe filter movement, dead-code removal, or CSV column pruning was applicable.",
        )

    rewritten = _ast_to_source(edited_tree, original_source)
    if rewritten == original_source:
        return RewriteResult(original_source, False, "AST unparse produced no source change.")
    return RewriteResult(rewritten, True, changes=tuple(changes))


def _eliminate_dead_assignments(
    source: str,
    base_dir: Path,
) -> tuple[str, list[RewriteChange], IRProgram, AnalysisResult]:
    """Remove unused read_csv and safe literal column-selection assignments."""
    try:
        parsed = parse_source(source, base_dir=base_dir)
    except SyntaxError as error:
        raise _RewriteUncertain(
            f"Could not parse source during dead-code analysis: {error}"
        ) from error
    if not parsed.supported:
        raise _RewriteUncertain(
            parsed.unsupported_reason or "Dead-code analysis found unsupported input."
        )

    changes: list[RewriteChange] = []

    while True:
        try:
            program = build_ir(parsed)
        except ValueError as error:
            raise _RewriteUncertain(
                f"Could not rebuild IR during dead-code analysis: {error}"
            ) from error
        analysis = analyze_columns(program)
        if not program.supported or not analysis.supported:
            raise _RewriteUncertain(
                program.unsupported_reason
                or analysis.unsupported_reason
                or "Dead-code analysis could not analyze the program."
            )

        statements = parsed.tree.body
        operations_at: dict[tuple[OperationKind, int, int], IROperation] = {}
        operation_indexes: dict[int, int] = {}
        for operation_index, operation in enumerate(program.operations):
            operation_indexes[id(operation)] = operation_index
            if operation.node is not None:
                line, column = _node_location(operation.node)
                operations_at[(operation.kind, line, column)] = operation

        removable: list[tuple[int, RewriteChange]] = []
        for statement_index, statement in enumerate(statements):
            target = _assignment_target(statement)
            if target is None or not isinstance(statement, ast.Assign):
                continue
            if _dataframe_result_is_used_later(
                parsed.tree.body,
                statement_index,
                target,
            ):
                continue

            value = statement.value
            line = statement.lineno
            if isinstance(value, ast.Call):
                operation = operations_at.get(
                    (OperationKind.READ_CSV, *_node_location(value))
                )
                if (
                    operation is None
                    or operation.result != target
                    or not isinstance(operation.node, ast.Call)
                ):
                    continue
                source_csv = _read_csv_path(value)
                if source_csv is None or _read_csv_header(source_csv, base_dir) is None:
                    continue
                reason = (
                    "The read_csv result is never used later and its CSV header "
                    "is available."
                )
                removable.append(
                    (
                        statement_index,
                        RewriteChange(
                            lineno=line,
                            source_csv=source_csv,
                            reason=reason,
                            action="dead_code",
                        ),
                    )
                )
                continue

            if not isinstance(value, ast.Subscript) or not isinstance(value.value, ast.Name):
                continue
            if not isinstance(value.slice, ast.List):
                continue
            operation = operations_at.get(
                (OperationKind.SELECT_COLUMNS, *_node_location(value))
            )
            if operation is None or operation.result != target:
                continue
            selected_columns = _literal_column_list(value.slice)
            if selected_columns is None:
                continue
            operation_index = operation_indexes[id(operation)]
            input_columns = _schema_before_definition(
                program,
                operation_index,
                value.value.id,
            )
            if (
                input_columns is None
                or not set(selected_columns).issubset(input_columns)
                or not _schema_has_available_sources(
                    program,
                    operation_index,
                    value.value.id,
                    base_dir,
                )
            ):
                continue
            removable.append(
                (
                    statement_index,
                    RewriteChange(
                        lineno=line,
                        source_csv=None,
                        reason=(
                            "The selected DataFrame result is never used later, "
                            "and every selected column is known to exist."
                        ),
                        action="dead_code",
                    ),
                )
            )

        if not removable:
            if not changes:
                return source, changes, program, analysis
            current_source = _ast_to_source(parsed.tree, source)
            try:
                final_program = parse_source(current_source, base_dir=base_dir)
            except SyntaxError as error:
                raise _RewriteUncertain(
                    f"Dead-code removal produced invalid syntax: {error}"
                ) from error
            if not final_program.supported:
                raise _RewriteUncertain(
                    final_program.unsupported_reason
                    or "Dead-code removal produced unsupported input."
                )
            try:
                program = build_ir(final_program)
            except ValueError as error:
                raise _RewriteUncertain(
                    f"Could not rebuild IR after dead-code removal: {error}"
                ) from error
            analysis = analyze_columns(program)
            if not program.supported or not analysis.supported:
                raise _RewriteUncertain(
                    program.unsupported_reason
                    or analysis.unsupported_reason
                    or "Could not analyze the dead-code result."
                )
            return current_source, changes, program, analysis

        for statement_index, _ in reversed(removable):
            del statements[statement_index]
        changes.extend(change for _, change in removable)


def _dataframe_result_is_used_later(
    statements: list[ast.stmt],
    statement_index: int,
    dataframe: str,
) -> bool:
    for statement in statements[statement_index + 1 :]:
        if isinstance(statement, ast.Assign):
            target = _assignment_target(statement)
            if target == dataframe:
                return _expression_loads_name(statement.value, dataframe)
        if any(
            isinstance(node, ast.Name)
            and node.id == dataframe
            and isinstance(node.ctx, ast.Load)
            for node in ast.walk(statement)
        ):
            return True
    return False


def _schema_has_available_sources(
    program: IRProgram,
    operation_index: int,
    dataframe: str,
    base_dir: Path,
) -> bool:
    def trace(
        name: str,
        before_index: int,
        visited: frozenset[int],
    ) -> bool:
        for index in range(before_index - 1, -1, -1):
            operation = program.operations[index]
            if operation.result != name:
                continue
            if index in visited or operation.columns is None:
                return False
            if operation.kind == OperationKind.READ_CSV:
                source_csv = operation.arguments.get("source_csv")
                return (
                    isinstance(source_csv, str)
                    and _read_csv_header(source_csv, base_dir) is not None
                )
            next_visited = visited | {index}
            return all(
                trace(input_name, index, next_visited)
                for input_name in operation.inputs
            )
        return False

    return trace(dataframe, operation_index, frozenset())


def _expression_loads_name(expression: ast.expr, name: str) -> bool:
    return any(
        isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, ast.Load)
        for node in ast.walk(expression)
    )


def _pushdown_filters(
    tree: ast.Module,
    program: IRProgram,
) -> list[RewriteChange]:
    operations_at: dict[tuple[OperationKind, int, int], IROperation] = {}
    operation_indexes: dict[int, int] = {}
    for index, operation in enumerate(program.operations):
        operation_indexes[id(operation)] = index
        if operation.node is not None:
            line, column = _node_location(operation.node)
            operations_at[(operation.kind, line, column)] = operation

    # Save candidates before changing the AST so IR source locations remain valid.
    moves: list[tuple[int, str, str, str, ast.expr, int, str]] = []
    statements = tree.body
    for index in range(len(statements) - 1):
        first, second = statements[index : index + 2]
        if not isinstance(first, ast.Assign) or not isinstance(second, ast.Assign):
            continue
        first_target = _assignment_target(first)
        second_target = _assignment_target(second)
        if first_target is None or second_target is None:
            continue

        producer: IROperation | None = None
        filter_operation: IROperation | None = None
        mode = ""
        source_name = ""
        intermediate = first_target
        condition: ast.expr | None = None

        if isinstance(first.value, ast.Subscript) and isinstance(second.value, ast.Subscript):
            producer = operations_at.get(
                (OperationKind.SELECT_COLUMNS, *_node_location(first.value))
            )
            filter_operation = operations_at.get(
                (OperationKind.FILTER, *_node_location(second.value))
            )
            if (
                producer is not None
                and filter_operation is not None
                and isinstance(first.value.value, ast.Name)
                and isinstance(second.value.value, ast.Name)
                and second.value.value.id == intermediate
                and producer.inputs == (first.value.value.id,)
                and filter_operation.inputs == (intermediate,)
                and producer.result == intermediate
                and filter_operation.result == second_target
            ):
                mode = "selection"
                source_name = first.value.value.id
                condition = second.value.slice

        if (
            not mode
            and isinstance(first.value, ast.Call)
            and isinstance(second.value, ast.Subscript)
        ):
            producer = operations_at.get(
                (OperationKind.SORT_VALUES, *_node_location(first.value))
            )
            filter_operation = operations_at.get(
                (OperationKind.FILTER, *_node_location(second.value))
            )
            if (
                producer is not None
                and filter_operation is not None
                and isinstance(first.value.func, ast.Attribute)
                and isinstance(first.value.func.value, ast.Name)
                and isinstance(second.value.value, ast.Name)
                and second.value.value.id == intermediate
                and producer.inputs == (first.value.func.value.id,)
                and filter_operation.inputs == (intermediate,)
                and producer.result == intermediate
                and filter_operation.result == second_target
                and _sort_allows_filter_pushdown(producer)
            ):
                mode = "sort"
                source_name = first.value.func.value.id
                condition = second.value.slice

        if (
            not mode
            or condition is None
            or producer is None
            or filter_operation is None
        ):
            continue
        if not _intermediate_used_only_by_filter(
            statements,
            index + 1,
            intermediate,
            second_target,
        ):
            continue

        producer_index = operation_indexes[id(producer)]
        source_columns = _schema_before_definition(
            program,
            producer_index,
            source_name,
        )
        if (
            source_columns is None
            or not filter_operation.condition_columns.issubset(source_columns)
        ):
            continue

        if mode == "selection":
            reason = (
                "Moved the row filter before a column selection; its predicate columns "
                "exist in the source and the selected intermediate has no other uses."
            )
        else:
            reason = (
                "Moved the row filter before a stable sort; the index is preserved "
                "and the sorted intermediate has no other uses."
            )
        moves.append(
            (
                index,
                mode,
                intermediate,
                source_name,
                copy.deepcopy(condition),
                filter_operation.lineno or getattr(second.value, "lineno", 1),
                reason,
            )
        )

    changes: list[RewriteChange] = []
    removed_statements: list[int] = []
    for index, mode, intermediate, source_name, condition, line, reason in moves:
        first = statements[index]
        second = statements[index + 1]
        if (
            not isinstance(first, ast.Assign)
            or not isinstance(second, ast.Assign)
            or second.value is None
        ):
            continue

        _rename_dataframe_references(condition, intermediate, source_name)
        moved_filter = ast.Subscript(
            value=ast.copy_location(ast.Name(id=source_name, ctx=ast.Load()), first.value),
            slice=condition,
            ctx=ast.Load(),
        )
        if mode == "selection":
            if not isinstance(first.value, ast.Subscript):
                continue
            projection = copy.deepcopy(first.value.slice)
            second.value = ast.Subscript(
                value=moved_filter,
                slice=projection,
                ctx=ast.Load(),
            )
        else:
            if not isinstance(first.value, ast.Call):
                continue
            sort_call = copy.deepcopy(first.value)
            if not isinstance(sort_call.func, ast.Attribute):
                continue
            sort_call.func.value = moved_filter
            second.value = sort_call

        removed_statements.append(index)
        changes.append(
            RewriteChange(
                lineno=line,
                source_csv=None,
                reason=reason,
                action="filter_pushdown",
            )
        )
    for index in reversed(removed_statements):
        del tree.body[index]
    return changes


def _sort_allows_filter_pushdown(operation: IROperation) -> bool:
    if operation.arguments.get("kind") not in {"stable", "mergesort"}:
        return False
    if operation.arguments.get("ignore_index") not in (None, False):
        return False
    by = operation.arguments.get("by")
    if isinstance(by, str):
        return True
    return isinstance(by, (tuple, list)) and len(by) == 1


def _intermediate_used_only_by_filter(
    statements: list[ast.stmt],
    filter_index: int,
    intermediate: str,
    filter_result: str,
) -> bool:
    if intermediate == filter_result:
        return True
    for statement in statements[filter_index + 1 :]:
        if any(
            isinstance(node, ast.Name)
            and node.id == intermediate
            and isinstance(node.ctx, ast.Load)
            for node in ast.walk(statement)
        ):
            return False
        if _assignment_target(statement) == intermediate:
            return True
    return True


def _assignment_target(statement: ast.stmt) -> str | None:
    if (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(statement.targets[0], ast.Name)
    ):
        return statement.targets[0].id
    return None


def _schema_before_definition(
    program: IRProgram,
    operation_index: int,
    dataframe: str,
) -> frozenset[str] | None:
    for operation in reversed(program.operations[:operation_index]):
        if operation.result == dataframe:
            return operation.columns
    return None


def _rename_dataframe_references(
    expression: ast.expr,
    old_name: str,
    new_name: str,
) -> None:
    if old_name == new_name:
        return
    for node in ast.walk(expression):
        if (
            isinstance(node, ast.Name)
            and node.id == old_name
            and isinstance(node.ctx, ast.Load)
        ):
            node.id = new_name


def _node_location(node: ast.AST) -> tuple[int, int]:
    return (
        getattr(node, "lineno", -1),
        getattr(node, "col_offset", -1),
    )


def _ast_to_source(tree: ast.Module, reference_source: str) -> str:
    ast.fix_missing_locations(tree)
    source = ast.unparse(tree)
    if reference_source.endswith(("\n", "\r")):
        source += "\n"
    return source


def _prune_read_csv_columns(
    tree: ast.Module,
    program: IRProgram,
    analysis: AnalysisResult,
    base_dir: Path,
) -> list[RewriteChange]:
    calls_by_location: dict[tuple[int, int], ast.Call] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _is_read_csv_call(node):
            location = _node_location(node)
            if location in calls_by_location:
                raise _RewriteUncertain("Ambiguous read_csv source location.")
            calls_by_location[location] = node

    changes: list[RewriteChange] = []
    for usage in analysis.read_csv_usage:
        if not usage.pruning_safe or usage.unused:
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

        call = calls_by_location.get(_node_location(operation.node))
        if call is None or _read_csv_path(call) != usage.source_csv:
            raise _RewriteUncertain("Could not match an analyzed read_csv to source.")

        header = _read_csv_header(usage.source_csv, base_dir)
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

        target_columns = tuple(column for column in header if column in usage.needed_columns)
        removed = tuple(
            column
            for column in header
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
                source_csv=usage.source_csv,
                reason="Columns are not live downstream.",
                columns_removed=removed,
            )
        )
    return changes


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
