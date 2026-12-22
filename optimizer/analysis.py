"""Backward column-liveness analysis for pandas pipeline IR."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .frontend import parse_source
from .ir import IRProgram, IROperation, OperationKind, build_ir


ColumnSet = frozenset[str] | None


@dataclass(frozen=True)
class DataFrameDefinition:
    """A distinct version of a DataFrame variable."""

    dataframe: str
    operation_index: int

    @property
    def label(self) -> str:
        """Return a stable one-based definition label for reports."""
        return f"{self.dataframe}@{self.operation_index + 1}"


@dataclass(frozen=True)
class ReadCSVUsage:
    """Column-pruning information for one read_csv definition."""

    operation_index: int
    definition: DataFrameDefinition
    source_csv: str | None
    needed_columns: ColumnSet
    unused_columns: ColumnSet
    pruning_safe: bool
    unused: bool


@dataclass
class LivenessResult:
    """Column requirements at operation boundaries and per definition.

    A None entry means all columns are required, but the schema is unknown.
    Definition keys distinguish variables that are reassigned.
    """

    live_in: list[ColumnSet] = field(default_factory=list)
    live_out: list[ColumnSet] = field(default_factory=list)
    live_by_definition: dict[DataFrameDefinition, ColumnSet] = field(default_factory=dict)


@dataclass
class AnalysisResult:
    """Liveness and read_csv pruning reports."""

    liveness: LivenessResult
    used_columns_by_dataframe: dict[str, ColumnSet]
    read_csv_usage: list[ReadCSVUsage] = field(default_factory=list)
    supported: bool = True
    unsupported_reason: str | None = None
    unsupported_line: int | None = None

    @property
    def used_columns_by_definition(self) -> dict[DataFrameDefinition, ColumnSet]:
        """Return liveness keyed by each individual DataFrame definition."""
        return self.liveness.live_by_definition


def analyze_columns(program: IRProgram) -> AnalysisResult:
    """Compute backwards liveness, separating each DataFrame assignment."""
    if not program.supported:
        return AnalysisResult(
            liveness=LivenessResult(),
            used_columns_by_dataframe={},
            supported=False,
            unsupported_reason=program.unsupported_reason,
            unsupported_line=program.unsupported_line,
        )

    operations = program.operations
    definitions_by_operation: list[DataFrameDefinition | None] = [None] * len(operations)
    input_definitions: list[tuple[DataFrameDefinition | None, ...]] = []
    schema_by_definition: dict[DataFrameDefinition, ColumnSet] = {}
    use_count: dict[DataFrameDefinition, int] = {}
    current_definition: dict[str, DataFrameDefinition] = {}

    for index, operation in enumerate(operations):
        resolved_inputs = tuple(current_definition.get(name) for name in operation.inputs)
        input_definitions.append(resolved_inputs)
        for definition in resolved_inputs:
            if definition is not None:
                use_count[definition] = use_count.get(definition, 0) + 1

        if operation.result is not None:
            definition = DataFrameDefinition(operation.result, index)
            definitions_by_operation[index] = definition
            schema_by_definition[definition] = operation.columns
            current_definition[operation.result] = definition

    needed_by_definition: dict[DataFrameDefinition, ColumnSet] = {}
    live_in: list[ColumnSet] = [frozenset() for _ in operations]
    live_out: list[ColumnSet] = [frozenset() for _ in operations]

    def normalize_need(
        definition: DataFrameDefinition | None,
        columns: ColumnSet,
    ) -> ColumnSet:
        if definition is None:
            return None
        schema = schema_by_definition[definition]
        if schema is None or columns is None:
            return None
        if not columns.issubset(schema):
            return None
        return columns

    def add_need(
        definition: DataFrameDefinition | None,
        columns: ColumnSet,
    ) -> ColumnSet:
        normalized = normalize_need(definition, columns)
        if definition is None:
            return normalized
        existing = needed_by_definition.get(definition, frozenset())
        if existing is None or normalized is None:
            needed_by_definition[definition] = None
        else:
            needed_by_definition[definition] = existing | normalized
        return normalized

    for index in range(len(operations) - 1, -1, -1):
        operation = operations[index]
        output_definition = definitions_by_operation[index]
        output_schema = (
            schema_by_definition[output_definition]
            if output_definition is not None
            else frozenset()
        )
        output_need = (
            needed_by_definition.get(output_definition, frozenset())
            if output_definition is not None
            else frozenset()
        )
        output_need = normalize_need(output_definition, output_need)
        live_out[index] = output_need

        local_needs: dict[int, ColumnSet] = {}

        def require_input(input_index: int, columns: ColumnSet) -> None:
            normalized = normalize_need(input_definitions[index][input_index], columns)
            existing = local_needs.get(input_index, frozenset())
            if existing is None or normalized is None:
                local_needs[input_index] = None
            else:
                local_needs[input_index] = existing | normalized

        if operation.kind in (OperationKind.PRINT, OperationKind.TO_CSV):
            if operation.kind == OperationKind.PRINT:
                input_columns = operation.arguments.get("input_columns", {})
                for input_index, dataframe in enumerate(operation.inputs):
                    columns = (
                        input_columns.get(dataframe)
                        if isinstance(input_columns, dict)
                        else operation.read_columns
                    )
                    require_input(input_index, columns)
            elif operation.inputs:
                require_input(0, operation.read_columns)
        elif operation.kind == OperationKind.READ_CSV:
            pass
        elif operation.kind == OperationKind.MERGE:
            _require_merge_inputs(
                operation,
                output_need,
                output_schema,
                input_definitions[index],
                schema_by_definition,
                require_input,
            )
        elif operation.kind in (OperationKind.FILTER, OperationKind.SORT_VALUES):
            if not operation.inputs:
                pass
            elif operation.columns is None or operation.read_columns is None:
                require_input(0, None)
            elif output_need is None:
                require_input(0, None)
            else:
                require_input(0, operation.read_columns | output_need)
        elif operation.kind == OperationKind.SELECT_COLUMNS:
            if operation.inputs:
                require_input(0, operation.read_columns)
        elif operation.kind == OperationKind.GROUPBY_AGGREGATION:
            if operation.inputs:
                require_input(0, operation.read_columns)
        elif operation.kind == OperationKind.ALIAS:
            _require_lineage_inputs(
                operation,
                output_need,
                require_input,
            )
        else:
            for input_index in range(len(operation.inputs)):
                require_input(input_index, None)

        for input_index, columns in local_needs.items():
            add_need(input_definitions[index][input_index], columns)
        live_in[index] = _union_column_sets(local_needs.values())

    live_by_definition = {
        definition: needed_by_definition.get(definition, frozenset())
        for definition in schema_by_definition
    }
    used_by_dataframe = _aggregate_by_dataframe(live_by_definition)
    read_csv_usage = _read_csv_reports(
        operations,
        definitions_by_operation,
        schema_by_definition,
        needed_by_definition,
        use_count,
    )
    return AnalysisResult(
        liveness=LivenessResult(
            live_in=live_in,
            live_out=live_out,
            live_by_definition=live_by_definition,
        ),
        used_columns_by_dataframe=used_by_dataframe,
        read_csv_usage=read_csv_usage,
    )


def _require_lineage_inputs(
    operation: IROperation,
    output_need: ColumnSet,
    require_input: Callable[[int, ColumnSet], None],
) -> None:
    if not operation.inputs:
        return
    if operation.columns is None or output_need is None:
        for index in range(len(operation.inputs)):
            require_input(index, None)
        return

    name_to_index = {name: index for index, name in enumerate(operation.inputs)}
    for output_column in output_need:
        refs = operation.column_lineage.get(output_column)
        if not refs:
            for index in range(len(operation.inputs)):
                require_input(index, None)
            return
        for ref in refs:
            input_index = name_to_index.get(ref.dataframe)
            if input_index is None:
                for index in range(len(operation.inputs)):
                    require_input(index, None)
                return
            require_input(input_index, frozenset({ref.column}))


def _require_merge_inputs(
    operation: IROperation,
    output_need: ColumnSet,
    output_schema: ColumnSet,
    input_definitions: tuple[DataFrameDefinition | None, ...],
    schemas: dict[DataFrameDefinition, ColumnSet],
    require_input: Callable[[int, ColumnSet], None],
) -> None:
    if len(operation.inputs) != 2:
        for index in range(len(operation.inputs)):
            require_input(index, None)
        return

    left_name, right_name = operation.inputs
    left_definition, right_definition = input_definitions
    left_schema = schemas.get(left_definition) if left_definition is not None else None
    right_schema = schemas.get(right_definition) if right_definition is not None else None
    if (
        operation.columns is None
        or output_schema is None
        or left_schema is None
        or right_schema is None
    ):
        require_input(0, None)
        require_input(1, None)
        return

    arguments = operation.arguments
    on_columns = arguments.get("on")
    if isinstance(on_columns, (tuple, list)):
        left_keys = right_keys = frozenset(on_columns)
    else:
        left_on = arguments.get("left_on")
        right_on = arguments.get("right_on")
        left_keys = frozenset(left_on) if isinstance(left_on, (tuple, list)) else frozenset()
        right_keys = (
            frozenset(right_on)
            if isinstance(right_on, (tuple, list))
            else frozenset()
        )
    required_left = set(left_keys)
    required_right = set(right_keys)
    demanded = output_schema if output_need is None else output_need
    suffixes = arguments.get("suffixes", ("_x", "_y"))
    if (
        not isinstance(suffixes, tuple)
        or len(suffixes) != 2
        or any(not isinstance(suffix, str) for suffix in suffixes)
    ):
        require_input(0, None)
        require_input(1, None)
        return
    left_suffix, right_suffix = suffixes
    input_positions = {left_name: 0, right_name: 1}

    for output_column in demanded:
        refs = operation.column_lineage.get(output_column)
        if not refs:
            require_input(0, None)
            require_input(1, None)
            return
        for ref in refs:
            input_index = input_positions.get(ref.dataframe)
            if input_index is None:
                require_input(0, None)
                require_input(1, None)
                return
            if input_index == 0:
                required_left.add(ref.column)
                if (
                    output_column == ref.column + left_suffix
                    and ref.column in left_schema
                    and ref.column in right_schema
                ):
                    required_right.add(ref.column)
            else:
                required_right.add(ref.column)
                if (
                    output_column == ref.column + right_suffix
                    and ref.column in left_schema
                    and ref.column in right_schema
                ):
                    required_left.add(ref.column)

    require_input(0, frozenset(required_left))
    require_input(1, frozenset(required_right))


def _read_csv_reports(
    operations: list[IROperation],
    definitions_by_operation: list[DataFrameDefinition | None],
    schemas: dict[DataFrameDefinition, ColumnSet],
    needed: dict[DataFrameDefinition, ColumnSet],
    use_count: dict[DataFrameDefinition, int],
) -> list[ReadCSVUsage]:
    reports = []
    for index, operation in enumerate(operations):
        if operation.kind != OperationKind.READ_CSV:
            continue
        definition = definitions_by_operation[index]
        if definition is None:
            continue
        schema = schemas[definition]
        unused = use_count.get(definition, 0) == 0
        if schema is None:
            needed_columns: ColumnSet = None
            unused_columns: ColumnSet = None
            pruning_safe = False
        else:
            needed_columns = (
                frozenset()
                if unused
                else needed.get(definition, frozenset())
            )
            if needed_columns is None:
                unused_columns = frozenset()
            else:
                unused_columns = schema - needed_columns
            pruning_safe = not unused and needed_columns is not None
        source_csv = operation.arguments.get("source_csv")
        reports.append(
            ReadCSVUsage(
                operation_index=index,
                definition=definition,
                source_csv=source_csv if isinstance(source_csv, str) else None,
                needed_columns=needed_columns,
                unused_columns=unused_columns,
                pruning_safe=pruning_safe,
                unused=unused,
            )
        )
    return reports


def _aggregate_by_dataframe(
    usage: dict[DataFrameDefinition, ColumnSet],
) -> dict[str, ColumnSet]:
    result: dict[str, ColumnSet] = {}
    for definition, columns in usage.items():
        existing = result.get(definition.dataframe, frozenset())
        if existing is None or columns is None:
            result[definition.dataframe] = None
        else:
            result[definition.dataframe] = existing | columns
    return result


def _union_column_sets(column_sets: Iterable[ColumnSet]) -> ColumnSet:
    result: set[str] = set()
    for columns in column_sets:
        if columns is None:
            return None
        result.update(columns)
    return frozenset(result)


def format_analysis_table(result: AnalysisResult) -> str:
    """Format read_csv liveness and pruning decisions as a table."""
    if not result.supported:
        return (
            f"UNSUPPORTED at line {result.unsupported_line}: "
            f"{result.unsupported_reason}"
        )
    headers = ("#", "definition", "CSV", "needed", "unused columns", "pruning safe", "status")
    rows = []
    for usage in result.read_csv_usage:
        rows.append(
            (
                str(usage.operation_index + 1),
                usage.definition.label,
                usage.source_csv or "?",
                _format_columns(usage.needed_columns),
                _format_columns(usage.unused_columns),
                "yes" if usage.pruning_safe else "no",
                "unused" if usage.unused else "used",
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


def _format_columns(columns: ColumnSet) -> str:
    if columns is None:
        return "ALL (unknown)"
    return "{" + ", ".join(sorted(columns)) + "}"


def main(argv: list[str] | None = None) -> int:
    """Print per-read_csv liveness and pruning decisions for a script."""
    parser = argparse.ArgumentParser(description="Analyze pandas pipeline column liveness")
    parser.add_argument("script", type=Path, help="Python script to analyze")
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path.cwd(),
        help="Base directory for relative CSV paths",
    )
    args = parser.parse_args(argv)
    source = args.script.read_text(encoding="utf-8")
    ir = build_ir(parse_source(source, base_dir=args.base_dir))
    print(format_analysis_table(analyze_columns(ir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
