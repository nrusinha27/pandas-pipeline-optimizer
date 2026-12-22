"""Parse pandas scripts and collect symbol information."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DataFrameSymbol:
    """One DataFrame variable known to the symbol table.

    variable: DataFrame variable name.
    source_csv: Source CSV path, or None when the source is not read_csv.
    known_columns: Known column names, or None when the columns are unknown.
    defining_line: Source line where the DataFrame variable was assigned.
    """

    variable: str
    source_csv: str | None
    known_columns: frozenset[str] | None
    defining_line: int


@dataclass
class SymbolTable:
    """DataFrame variables collected while parsing a straight-line script."""

    dataframes: dict[str, DataFrameSymbol] = field(default_factory=dict)


@dataclass(frozen=True)
class ColumnSchema:
    """A DataFrame column schema; None means that the columns are unknown."""

    columns: frozenset[str] | None


@dataclass(frozen=True)
class ParsedProgram:
    """The parser output passed to IR construction.

    source: Original Python source text.
    tree: Python AST for the source.
    symbols: DataFrame-only symbol table produced from the source.
    """

    source: str
    tree: ast.Module
    symbols: SymbolTable


def parse_source(source: str) -> ParsedProgram:
    """Parse source and build a symbol table, or raise for invalid Python."""
    raise NotImplementedError("IR setup step only")


def build_ast(source: str) -> ast.Module:
    """Return the AST for source text."""
    raise NotImplementedError("IR setup step only")


def build_symbol_table(source: str) -> SymbolTable:
    """Return a DataFrame-only symbol table for source text."""
    raise NotImplementedError("IR setup step only")

