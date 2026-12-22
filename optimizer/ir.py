"""Intermediate representation types for straight-line pandas pipelines."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


class OperationKind(str, Enum):
    """Supported pandas operations."""

    READ_CSV = "read_csv"
    FILTER = "filter"
    SELECT_COLUMNS = "select_columns"
    MERGE = "merge"
    GROUPBY_AGGREGATION = "groupby_aggregation"
    SORT_VALUES = "sort_values"
    TO_CSV = "to_csv"
    PRINT = "print"


@dataclass
class ColumnRef:
    """A column used or produced by an expression.

    dataframe: DataFrame variable name.
    column: Column name.
    """

    dataframe: str
    column: str


@dataclass
class IROperation:
    """One operation in a pandas pipeline.

    lineno: Original source line, if it can be identified.
    node: Original AST node, if it can be retained.
    condition_columns: Columns read by a boolean filter condition.
    """

    kind: OperationKind
    result: str | None = None
    inputs: tuple[str, ...] = ()
    columns: frozenset[str] = frozenset()
    arguments: dict[str, object] = field(default_factory=dict)
    lineno: int | None = None
    node: ast.AST | None = None
    condition_columns: frozenset[str] = frozenset()


@dataclass
class IRProgram:
    """Ordered IR statements for a straight-line script."""

    operations: list[IROperation] = field(default_factory=list)

    def append(self, operation: IROperation) -> None:
        """Append an operation to the program."""
        self.operations.append(operation)

    def iter_operations(self) -> Iterable[IROperation]:
        """Yield operations in source order."""
        return iter(self.operations)


def build_ir(parsed: object) -> IRProgram:
    """Build an IR program from a parsed AST and symbol table."""
    raise NotImplementedError("IR setup step only")

