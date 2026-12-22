"""Intermediate representation types and construction for pandas pipelines."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable

from .frontend import ParsedProgram, _csv_header, _string_sequence, parse_source


class OperationKind(str, Enum):
    """Supported pandas operations represented in the IR."""

    READ_CSV = "read_csv"
    FILTER = "filter"
    SELECT_COLUMNS = "select_columns"
    MERGE = "merge"
    GROUPBY_AGGREGATION = "groupby_aggregation"
    SORT_VALUES = "sort_values"
    ALIAS = "alias"
    TO_CSV = "to_csv"
    PRINT = "print"


@dataclass(frozen=True)
class ColumnRef:
    """An input table and column contributing to an output column."""

    dataframe: str
    column: str


@dataclass
class IROperation:
    """One operation in a pandas pipeline.

    columns: Output columns, or None when their schema is unknown.
    read_columns: Columns read by the operation, or None when all columns
        are read but the input schema is unknown.
    column_lineage: Mapping from output columns to their immediate input refs.
    """

    kind: OperationKind
    result: str | None = None
    inputs: tuple[str, ...] = ()
    columns: frozenset[str] | None = None
    arguments: dict[str, object] = field(default_factory=dict)
    lineno: int | None = None
    node: ast.AST | None = None
    condition_columns: frozenset[str] = frozenset()
    read_columns: frozenset[str] | None = frozenset()
    column_lineage: dict[str, tuple[ColumnRef, ...]] = field(default_factory=dict)

    @property
    def output_columns(self) -> frozenset[str] | None:
        """Return the output schema (None means unknown)."""
        return self.columns


@dataclass
class IRProgram:
    """Ordered IR statements and frontend support status."""

    operations: list[IROperation] = field(default_factory=list)
    supported: bool = True
    unsupported_reason: str | None = None
    unsupported_line: int | None = None

    def append(self, operation: IROperation) -> None:
        """Append an operation to the program."""
        self.operations.append(operation)

    def iter_operations(self) -> Iterable[IROperation]:
        """Yield operations in source order."""
        return iter(self.operations)


@dataclass(frozen=True)
class _FrameState:
    """Known output columns for an IR DataFrame variable."""

    columns: frozenset[str] | None


class _IRBuilder:
    def __init__(self, parsed: ParsedProgram, program: IRProgram) -> None:
        self.parsed = parsed
        self.program = program
        self.frames: dict[str, _FrameState] = {}
        self.reserved_names = {
            node.id for node in ast.walk(parsed.tree) if isinstance(node, ast.Name)
        }
        self.temp_counter = 0

    def build(self) -> IRProgram:
        """Lower validated top-level assignments and output statements."""
        for statement in self.parsed.tree.body:
            if isinstance(statement, ast.Assign):
                result = statement.targets[0].id
                self._lower_expression(statement.value, result)
            elif isinstance(statement, ast.Expr):
                self._lower_output(statement.value)
        return self.program

    def _lower_output(self, expression: ast.expr) -> None:
        if not isinstance(expression, ast.Call):
            return

        if isinstance(expression.func, ast.Name) and expression.func.id == "print":
            inputs = tuple(self._lower_expression(argument) for argument in expression.args)
            input_columns = {
                name: self.frames[name].columns
                for name in inputs
            }
            reads = _union_known_columns(input_columns.values())
            self.program.append(
                IROperation(
                    kind=OperationKind.PRINT,
                    inputs=inputs,
                    columns=frozenset(),
                    arguments={"input_columns": input_columns},
                    lineno=expression.lineno,
                    node=expression,
                    read_columns=reads,
                )
            )
            return

        if isinstance(expression.func, ast.Attribute) and expression.func.attr == "to_csv":
            dataframe = self._lower_expression(expression.func.value)
            state = self.frames[dataframe]
            keywords = {keyword.arg: keyword.value for keyword in expression.keywords}
            requested_columns = _literal_string_sequence(keywords.get("columns"))
            if requested_columns is None:
                reads = state.columns
            else:
                reads = frozenset(requested_columns)
            arguments: dict[str, object] = {
                "positional": tuple(ast.literal_eval(value) for value in expression.args),
                "keywords": {
                    name: ast.literal_eval(value)
                    for name, value in keywords.items()
                },
                "input_columns": {dataframe: state.columns},
            }
            self.program.append(
                IROperation(
                    kind=OperationKind.TO_CSV,
                    inputs=(dataframe,),
                    columns=frozenset(),
                    arguments=arguments,
                    lineno=expression.lineno,
                    node=expression,
                    read_columns=reads,
                )
            )

    def _lower_expression(
        self,
        expression: ast.expr,
        result: str | None = None,
    ) -> str:
        if isinstance(expression, ast.Name):
            if result is None:
                return expression.id
            state = self.frames[expression.id]
            lineage = {
                column: (ColumnRef(expression.id, column),)
                for column in state.columns or ()
            }
            self._emit(
                OperationKind.ALIAS,
                result,
                (expression.id,),
                state.columns,
                expression,
                arguments={"alias": True},
                column_lineage=lineage,
            )
            return result

        if isinstance(expression, ast.Subscript):
            dataframe = self._lower_expression(expression.value)
            state = self.frames[dataframe]
            output = result or self._new_temp()
            selected = _literal_string_sequence(expression.slice)
            if selected is not None:
                output_columns = frozenset(selected)
                lineage = {
                    column: (ColumnRef(dataframe, column),)
                    for column in output_columns
                }
                self._emit(
                    OperationKind.SELECT_COLUMNS,
                    output,
                    (dataframe,),
                    output_columns,
                    expression,
                    read_columns=output_columns,
                    arguments={"selected_columns": tuple(selected)},
                    column_lineage=lineage,
                )
            else:
                condition_columns = _condition_columns(expression.slice)
                lineage = {
                    column: (ColumnRef(dataframe, column),)
                    for column in state.columns or ()
                }
                self._emit(
                    OperationKind.FILTER,
                    output,
                    (dataframe,),
                    state.columns,
                    expression,
                    read_columns=condition_columns,
                    condition_columns=condition_columns,
                    column_lineage=lineage,
                )
            return output

        if isinstance(expression, ast.Call):
            if _is_read_csv_call(expression):
                return self._lower_read_csv(expression, result)
            if isinstance(expression.func, ast.Attribute):
                if expression.func.attr == "sort_values":
                    return self._lower_sort(expression, result)
                if expression.func.attr == "merge":
                    return self._lower_merge(expression, result)
                if expression.func.attr == "agg":
                    return self._lower_groupby_aggregation(expression, result)

        raise ValueError(
            f"Frontend accepted an expression that IR cannot lower: "
            f"{type(expression).__name__} at line {getattr(expression, 'lineno', '?')}"
        )

    def _lower_read_csv(self, call: ast.Call, result: str | None) -> str:
        output = result or self._new_temp()
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        path_node = call.args[0] if call.args else keywords["filepath_or_buffer"]
        source_csv = ast.literal_eval(path_node)
        usecols = _literal_string_sequence(keywords.get("usecols"))
        csv_columns = _csv_header(source_csv, self.parsed.base_dir)
        columns = (
            frozenset(usecols)
            if usecols is not None
            else csv_columns
        )
        lineage = {
            column: (ColumnRef(source_csv, column),)
            for column in columns or ()
        }
        self._emit(
            OperationKind.READ_CSV,
            output,
            (),
            columns,
            call,
            arguments={"source_csv": source_csv, "usecols": usecols},
            column_lineage=lineage,
        )
        return output

    def _lower_sort(self, call: ast.Call, result: str | None) -> str:
        dataframe = self._lower_expression(call.func.value)
        state = self.frames[dataframe]
        output = result or self._new_temp()
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        by_node = call.args[0] if call.args else keywords["by"]
        sort_columns = frozenset(_literal_string_sequence(by_node) or ())
        arguments = {
            name: ast.literal_eval(value)
            for name, value in keywords.items()
        }
        if call.args:
            arguments["by"] = _sequence_as_argument(by_node)
        lineage = {
            column: (ColumnRef(dataframe, column),)
            for column in state.columns or ()
        }
        self._emit(
            OperationKind.SORT_VALUES,
            output,
            (dataframe,),
            state.columns,
            call,
            read_columns=sort_columns,
            arguments=arguments,
            column_lineage=lineage,
        )
        return output

    def _lower_merge(self, call: ast.Call, result: str | None) -> str:
        left = self._lower_expression(call.func.value)
        right = call.args[0].id
        left_state = self.frames[left]
        right_state = self.frames[right]
        output = result or self._new_temp()
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        on_columns = _literal_string_sequence(keywords.get("on"))
        left_keys = _literal_string_sequence(keywords.get("left_on"))
        right_keys = _literal_string_sequence(keywords.get("right_on"))
        if on_columns is not None:
            left_keys = right_keys = on_columns
        else:
            left_keys = left_keys or ()
            right_keys = right_keys or ()

        how = ast.literal_eval(keywords["how"]) if "how" in keywords else "inner"
        suffixes = (
            ast.literal_eval(keywords["suffixes"])
            if "suffixes" in keywords
            else ("_x", "_y")
        )
        output_columns, lineage = _merge_output_schema(
            left,
            left_state.columns,
            right,
            right_state.columns,
            tuple(left_keys),
            tuple(right_keys),
            tuple(suffixes),
        )
        arguments: dict[str, object] = {
            "how": how,
            "on": tuple(on_columns) if on_columns is not None else None,
            "left_on": tuple(left_keys) if on_columns is None else None,
            "right_on": tuple(right_keys) if on_columns is None else None,
            "suffixes": tuple(suffixes),
        }
        self._emit(
            OperationKind.MERGE,
            output,
            (left, right),
            output_columns,
            call,
            read_columns=frozenset(left_keys) | frozenset(right_keys),
            arguments=arguments,
            column_lineage=lineage,
        )
        return output

    def _lower_groupby_aggregation(self, call: ast.Call, result: str | None) -> str:
        groupby = call.func.value
        dataframe = self._lower_expression(groupby.func.value)
        group_keywords = {keyword.arg: keyword.value for keyword in groupby.keywords}
        group_node = groupby.args[0] if groupby.args else group_keywords["by"]
        group_columns = _literal_string_sequence(group_node) or ()
        aggregations = {
            keyword.arg: ast.literal_eval(keyword.value)
            for keyword in call.keywords
        }
        read_columns = set(group_columns)
        read_columns.update(aggregation[0] for aggregation in aggregations.values())
        output_columns = frozenset(set(group_columns) | set(aggregations))
        lineage: dict[str, tuple[ColumnRef, ...]] = {
            column: (ColumnRef(dataframe, column),)
            for column in group_columns
        }
        for output_column, aggregation in aggregations.items():
            input_column = aggregation[0]
            lineage[output_column] = (ColumnRef(dataframe, input_column),)

        output = result or self._new_temp()
        self._emit(
            OperationKind.GROUPBY_AGGREGATION,
            output,
            (dataframe,),
            output_columns,
            call,
            read_columns=frozenset(read_columns),
            arguments={
                "groupby": tuple(group_columns),
                "aggregations": aggregations,
                "as_index": False,
            },
            column_lineage=lineage,
        )
        return output

    def _emit(
        self,
        kind: OperationKind,
        result: str,
        inputs: tuple[str, ...],
        columns: frozenset[str] | None,
        node: ast.AST,
        *,
        read_columns: frozenset[str] | None = frozenset(),
        condition_columns: frozenset[str] = frozenset(),
        arguments: dict[str, object] | None = None,
        column_lineage: dict[str, tuple[ColumnRef, ...]] | None = None,
    ) -> None:
        self.program.append(
            IROperation(
                kind=kind,
                result=result,
                inputs=inputs,
                columns=columns,
                arguments=arguments or {},
                lineno=getattr(node, "lineno", None),
                node=node,
                condition_columns=condition_columns,
                read_columns=read_columns,
                column_lineage=column_lineage or {},
            )
        )
        self.frames[result] = _FrameState(columns)

    def _new_temp(self) -> str:
        while True:
            self.temp_counter += 1
            name = f"_ir_tmp_{self.temp_counter}"
            if name not in self.reserved_names:
                self.reserved_names.add(name)
                return name


def build_ir(parsed: ParsedProgram) -> IRProgram:
    """Build ordered IR operations from a frontend-validated program."""
    if not parsed.supported:
        return IRProgram(
            supported=False,
            unsupported_reason=parsed.unsupported_reason,
            unsupported_line=parsed.unsupported_line,
        )
    return _IRBuilder(parsed, IRProgram()).build()


def _is_read_csv_call(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "read_csv"
    ) or isinstance(call.func, ast.Name)


def _literal_string_sequence(node: ast.expr | None) -> tuple[str, ...] | None:
    return _string_sequence(node)


def _sequence_as_argument(node: ast.expr) -> object:
    value = ast.literal_eval(node)
    return value


def _condition_columns(condition: ast.expr) -> frozenset[str]:
    return frozenset(
        node.slice.value
        for node in ast.walk(condition)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    )


def _union_known_columns(
    column_sets: Iterable[frozenset[str] | None],
) -> frozenset[str] | None:
    union: set[str] = set()
    for columns in column_sets:
        if columns is None:
            return None
        union.update(columns)
    return frozenset(union)


def _merge_output_schema(
    left_name: str,
    left_columns: frozenset[str] | None,
    right_name: str,
    right_columns: frozenset[str] | None,
    left_keys: tuple[str, ...],
    right_keys: tuple[str, ...],
    suffixes: tuple[str, str],
) -> tuple[frozenset[str] | None, dict[str, tuple[ColumnRef, ...]]]:
    if left_columns is None or right_columns is None:
        return None, {}

    collapsed_pairs = {
        (left_key, right_key)
        for left_key, right_key in zip(left_keys, right_keys)
        if left_key == right_key
    }
    collapsed_left = {pair[0] for pair in collapsed_pairs}
    collapsed_right = {pair[1] for pair in collapsed_pairs}
    common = (set(left_columns) & set(right_columns)) - collapsed_left
    output = set(left_columns) | (set(right_columns) - collapsed_right)
    lineage: dict[str, list[ColumnRef]] = {}

    for column in left_columns:
        if column in common:
            output.discard(column)
            left_output = column + suffixes[0]
            right_output = column + suffixes[1]
            output.update((left_output, right_output))
            lineage[left_output] = [ColumnRef(left_name, column)]
            lineage[right_output] = [ColumnRef(right_name, column)]
        elif column in collapsed_left:
            lineage[column] = [
                ColumnRef(left_name, column),
                ColumnRef(right_name, column),
            ]
        else:
            lineage[column] = [ColumnRef(left_name, column)]

    for column in right_columns:
        if column in collapsed_right:
            continue
        if column in common:
            continue
        lineage[column] = [ColumnRef(right_name, column)]

    return frozenset(output), {
        column: tuple(refs) for column, refs in lineage.items()
    }


def format_ir_table(program: IRProgram) -> str:
    """Return a readable fixed-width table for an IR program."""
    if not program.supported:
        return (
            f"UNSUPPORTED at line {program.unsupported_line}: "
            f"{program.unsupported_reason}"
        )

    headers = ("#", "kind", "result", "inputs", "reads", "outputs", "line", "details")
    rows = []
    for index, operation in enumerate(program.operations, start=1):
        reads = "ALL (unknown)" if operation.read_columns is None else _format_names(operation.read_columns)
        outputs = "UNKNOWN" if operation.columns is None else _format_names(operation.columns)
        details = repr(operation.arguments)
        if operation.column_lineage:
            details += f" | lineage={_format_lineage(operation.column_lineage)}"
        rows.append(
            (
                str(index),
                operation.kind.value,
                operation.result or "-",
                ", ".join(operation.inputs) or "-",
                reads,
                outputs,
                str(operation.lineno or "-"),
                details,
            )
        )

    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rows))
        for column in range(len(headers))
    ]
    lines = [
        " | ".join(headers[column].ljust(widths[column]) for column in range(len(headers))),
        "-+-".join("-" * width for width in widths),
    ]
    lines.extend(
        " | ".join(row[column].ljust(widths[column]) for column in range(len(headers)))
        for row in rows
    )
    return "\n".join(lines)


def _format_names(values: Iterable[str]) -> str:
    return "{" + ", ".join(sorted(values)) + "}"


def _format_lineage(lineage: dict[str, tuple[ColumnRef, ...]]) -> str:
    return "; ".join(
        f"{output} <- {', '.join(f'{ref.dataframe}.{ref.column}' for ref in refs)}"
        for output, refs in sorted(lineage.items())
    )


def main(argv: list[str] | None = None) -> int:
    """Parse a script and print its IR as a readable table."""
    parser = argparse.ArgumentParser(description="Print pandas pipeline IR")
    parser.add_argument("script", type=Path, help="Python script to inspect")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path.cwd(),
        help="Base directory for relative CSV paths (defaults to current directory)",
    )
    args = parser.parse_args(argv)
    parsed = parse_source(
        args.script.read_text(encoding="utf-8"),
        base_dir=args.base_dir,
    )
    print(format_ir_table(build_ir(parsed)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
