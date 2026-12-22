"""Build Graphviz data-flow graphs from pipeline IR and liveness analysis."""

from __future__ import annotations

from .analysis import AnalysisResult, DataFrameDefinition
from .ir import IRProgram


def build_data_flow_dot(
    program: IRProgram,
    analysis: AnalysisResult,
) -> str:
    """Return DOT text with one node per operation and liveness-labelled edges."""
    lines = [
        "digraph pandas_pipeline {",
        "  graph [rankdir=LR];",
        '  node [shape=box, style="rounded,filled", fontname="sans-serif"];',
        '  edge [fontname="sans-serif"];',
    ]
    if not program.supported or not analysis.supported:
        reason = (
            program.unsupported_reason
            or analysis.unsupported_reason
            or "The program is unsupported."
        )
        line = program.unsupported_line or analysis.unsupported_line
        location = f" at line {line}" if line is not None else ""
        lines.append(
            "  status [shape=note, fillcolor=\"#f8d7da\", label="
            + _quote(f"Unsupported{location}: {reason}")
            + "];"
        )
        lines.append("}")
        return "\n".join(lines)
    if not program.operations:
        lines.append(
            '  status [shape=note, fillcolor="#e2e3e5", label="No pipeline operations."];'
        )
        lines.append("}")
        return "\n".join(lines)

    definitions = analysis.liveness.live_by_definition
    current_definition: dict[str, int] = {}
    version_count: dict[str, int] = {}
    result_labels: dict[int, str] = {}
    consumed_definitions: set[int] = set()
    edges: list[tuple[int, int, str]] = []

    for operation_index, operation in enumerate(program.operations):
        for input_name in operation.inputs:
            producer_index = current_definition.get(input_name)
            if producer_index is None:
                continue
            definition = DataFrameDefinition(input_name, producer_index)
            needed_columns = definitions.get(definition)
            edges.append(
                (
                    producer_index,
                    operation_index,
                    f"needed: {_columns_text(needed_columns)}",
                )
            )
            consumed_definitions.add(producer_index)

        if operation.result is not None:
            version = version_count.get(operation.result, 0) + 1
            version_count[operation.result] = version
            result_labels[operation_index] = f"{operation.result}@{version}"
            current_definition[operation.result] = operation_index

    for operation_index, operation in enumerate(program.operations):
        label_parts = [
            f"Line {operation.lineno if operation.lineno is not None else '?'}",
            operation.kind.value,
        ]
        if operation.result is not None:
            label_parts.append(f"result: {result_labels[operation_index]}")
            label_parts.append(f"output: {_columns_text(operation.columns)}")
            if operation_index not in consumed_definitions:
                label_parts.append("UNUSED RESULT")
        else:
            label_parts.append("output operation")
        fillcolor = (
            "#fff0c2"
            if operation.result is not None and operation_index not in consumed_definitions
            else "#e8f0fe"
        )
        lines.append(
            f"  op_{operation_index} [fillcolor={_quote(fillcolor)}, label="
            + _quote("\n".join(label_parts))
            + "];"
        )

    for source_index, target_index, label in edges:
        lines.append(
            f"  op_{source_index} -> op_{target_index} [label={_quote(label)}];"
        )
    lines.append("}")
    return "\n".join(lines)


def _columns_text(columns: frozenset[str] | None) -> str:
    if columns is None:
        return "unknown / all"
    return ", ".join(sorted(columns)) or "(none)"


def _quote(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
    )
    return f'"{escaped}"'
