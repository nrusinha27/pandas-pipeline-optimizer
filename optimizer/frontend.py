"""Tokenize and parse supported straight-line pandas scripts without executing them."""

from __future__ import annotations

import argparse
import ast
import csv
import io
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pformat


@dataclass(frozen=True)
class TokenInfo:
    """A Python token and its source location.

    token_type: Numeric token category from tokenize.
    text: Exact token text.
    line: One-based source line.
    column: Zero-based source column, as reported by tokenize.
    """

    token_type: int
    text: str
    line: int
    column: int


@dataclass(frozen=True)
class DataFrameSymbol:
    """One DataFrame variable known to the symbol table.

    variable: DataFrame variable name.
    source_csv: Literal CSV path, or None when there is no single CSV source.
    known_columns: Known column names, or None when the columns are unknown.
    defining_line: Source line where this variable was most recently assigned.
    """

    variable: str
    source_csv: str | None
    known_columns: frozenset[str] | None
    defining_line: int


@dataclass
class SymbolTable:
    """DataFrame variables and support status for one source program."""

    dataframes: dict[str, DataFrameSymbol] = field(default_factory=dict)
    supported: bool = True
    unsupported_reason: str | None = None
    unsupported_line: int | None = None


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
    base_dir: Path = field(default_factory=Path.cwd)

    @property
    def supported(self) -> bool:
        """Whether every statement and operation was understood."""
        return self.symbols.supported

    @property
    def unsupported_reason(self) -> str | None:
        """Reason the program is unsupported, if any."""
        return self.symbols.unsupported_reason

    @property
    def unsupported_line(self) -> int | None:
        """Line of the first unsupported statement, if any."""
        return self.symbols.unsupported_line


class _UnsupportedSyntax(Exception):
    """Internal signal used to stop analysis at the first unclear statement."""

    def __init__(self, reason: str, node: ast.AST) -> None:
        super().__init__(reason)
        self.reason = reason
        self.node = node


def tokenize_source(source: str) -> list[TokenInfo]:
    """Return all lexical tokens with token category, text, line, and column."""
    return [
        TokenInfo(
            token_type=token.type,
            text=token.string,
            line=token.start[0],
            column=token.start[1],
        )
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
    ]


def parse_source(
    source: str,
    base_dir: str | Path | None = None,
) -> ParsedProgram:
    """Parse source and summarize supported DataFrame variables.

    Syntax errors are raised as SyntaxError. Unsupported but valid programs
    are returned with a false supported flag and the first reason and line.
    """
    tree = build_ast(source)
    csv_base_dir = Path.cwd() if base_dir is None else Path(base_dir)
    symbols = _build_symbol_table(tree, csv_base_dir)
    return ParsedProgram(
        source=source,
        tree=tree,
        symbols=symbols,
        base_dir=csv_base_dir,
    )


def build_ast(source: str) -> ast.Module:
    """Parse source text into a Python AST without executing it."""
    return ast.parse(source, mode="exec")


def build_symbol_table(
    source: str,
    base_dir: str | Path | None = None,
) -> SymbolTable:
    """Return DataFrame metadata and support status for the source program."""
    return _build_symbol_table(build_ast(source), base_dir)


def _build_symbol_table(
    tree: ast.Module,
    base_dir: str | Path | None,
) -> SymbolTable:
    symbols = SymbolTable()
    pandas_aliases: set[str] = set()
    read_csv_aliases: set[str] = set()
    csv_base_dir = Path.cwd() if base_dir is None else Path(base_dir)

    try:
        for statement in tree.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                _read_import(statement, pandas_aliases, read_csv_aliases)
            elif isinstance(statement, ast.Assign):
                _read_assignment(
                    statement,
                    symbols,
                    pandas_aliases,
                    read_csv_aliases,
                    csv_base_dir,
                )
            elif isinstance(statement, ast.Expr):
                _read_expression(
                    statement.value,
                    symbols,
                    pandas_aliases,
                    read_csv_aliases,
                    csv_base_dir,
                )
            else:
                _unsupported(
                    statement,
                    f"Unsupported statement: {type(statement).__name__}",
                )
    except _UnsupportedSyntax as error:
        symbols.supported = False
        symbols.unsupported_reason = error.reason
        symbols.unsupported_line = getattr(error.node, "lineno", 1)

    return symbols


def _read_import(
    statement: ast.Import | ast.ImportFrom,
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
) -> None:
    if isinstance(statement, ast.Import):
        for alias in statement.names:
            if alias.name != "pandas":
                _unsupported(statement, f"Unsupported import: {alias.name}")
            pandas_aliases.add(alias.asname or "pandas")
        return

    if statement.module != "pandas" or statement.level:
        _unsupported(statement, "Only imports from pandas are supported")
    for alias in statement.names:
        if alias.name != "read_csv":
            _unsupported(statement, f"Unsupported pandas import: {alias.name}")
        read_csv_aliases.add(alias.asname or alias.name)


def _read_assignment(
    statement: ast.Assign,
    symbols: SymbolTable,
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
    base_dir: Path,
) -> None:
    if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
        _unsupported(statement, "Only assignment to one DataFrame variable is supported")

    variable = statement.targets[0].id
    if variable in pandas_aliases or variable in read_csv_aliases:
        _unsupported(statement, "Assignment shadows a pandas import alias")
    value = _infer_dataframe(
        statement.value,
        symbols.dataframes,
        pandas_aliases,
        read_csv_aliases,
        base_dir,
    )
    symbols.dataframes[variable] = DataFrameSymbol(
        variable=variable,
        source_csv=value.source_csv,
        known_columns=value.known_columns,
        defining_line=statement.lineno,
    )


def _read_expression(
    expression: ast.expr,
    symbols: SymbolTable,
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
    base_dir: Path,
) -> None:
    if not isinstance(expression, ast.Call):
        _unsupported(expression, "Only print and to_csv expression statements are supported")

    if isinstance(expression.func, ast.Name) and expression.func.id == "print":
        if expression.keywords:
            _unsupported(expression, "print keyword arguments are not supported")
        if not expression.args:
            return
        for argument in expression.args:
            _infer_dataframe(
                argument,
                symbols.dataframes,
                pandas_aliases,
                read_csv_aliases,
                base_dir,
            )
        return

    if isinstance(expression.func, ast.Attribute) and expression.func.attr == "to_csv":
        _infer_dataframe(
            expression.func.value,
            symbols.dataframes,
            pandas_aliases,
            read_csv_aliases,
            base_dir,
        )
        if len(expression.args) > 1:
            _unsupported(expression, "to_csv accepts at most one positional path")
        if any(not _is_literal(value) for value in expression.args):
            _unsupported(expression, "to_csv arguments must be literal values")
        keywords = _keywords(expression)
        allowed_options = {
            "path_or_buf",
            "index",
            "sep",
            "na_rep",
            "float_format",
            "columns",
            "header",
            "mode",
            "encoding",
            "compression",
            "date_format",
            "doublequote",
            "escapechar",
            "decimal",
            "errors",
            "lineterminator",
            "quoting",
        }
        if set(keywords) - allowed_options:
            _unsupported(expression, "Unsupported to_csv option")
        if any(not _is_literal(value) for value in keywords.values()):
            _unsupported(expression, "to_csv keyword arguments must be literal values")
        if expression.args and "path_or_buf" in keywords:
            _unsupported(expression, "to_csv path cannot be specified twice")
        path_node = expression.args[0] if expression.args else keywords.get("path_or_buf")
        if path_node is not None:
            path_value = ast.literal_eval(path_node)
            if path_value is not None and not isinstance(path_value, str):
                _unsupported(expression, "to_csv path must be a literal string or None")
        return

    _unsupported(expression, "Unsupported expression statement")


def _infer_dataframe(
    expression: ast.expr,
    dataframes: dict[str, DataFrameSymbol],
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
    base_dir: Path,
) -> DataFrameSymbol:
    line = getattr(expression, "lineno", 1)

    if isinstance(expression, ast.Name):
        if expression.id not in dataframes:
            _unsupported(expression, f"Unknown DataFrame variable: {expression.id}")
        return dataframes[expression.id]

    if isinstance(expression, ast.Subscript):
        dataframe = _infer_dataframe(
            expression.value,
            dataframes,
            pandas_aliases,
            read_csv_aliases,
            base_dir,
        )
        columns = _string_sequence(expression.slice)
        if columns is not None:
            if not isinstance(expression.slice, ast.List):
                _unsupported(expression, "Column selection must use a list of names")
            if len(set(columns)) != len(columns):
                _unsupported(expression, "Duplicate column selection is unsupported")
            if dataframe.known_columns is not None and not set(columns).issubset(
                dataframe.known_columns
            ):
                _unsupported(expression, "Column selection refers to an unknown column")
            return DataFrameSymbol(
                variable=dataframe.variable,
                source_csv=dataframe.source_csv,
                known_columns=(
                    frozenset(columns) if dataframe.known_columns is not None else None
                ),
                defining_line=line,
            )

        if not isinstance(expression.value, ast.Name):
            _unsupported(expression, "Filters must be applied directly to a named DataFrame")
        condition_columns = _filter_columns(expression.slice, dataframes, expression.value.id)
        if dataframe.known_columns is not None and not condition_columns.issubset(
            dataframe.known_columns
        ):
            _unsupported(expression, "Filter refers to an unknown column")
        return DataFrameSymbol(
            variable=dataframe.variable,
            source_csv=dataframe.source_csv,
            known_columns=dataframe.known_columns,
            defining_line=line,
        )

    if isinstance(expression, ast.Call):
        if _is_read_csv(expression, pandas_aliases, read_csv_aliases):
            return _read_csv_symbol(expression, line, base_dir)
        if isinstance(expression.func, ast.Attribute):
            method = expression.func.attr
            if method == "merge":
                return _merge_symbol(
                    expression,
                    dataframes,
                    pandas_aliases,
                    read_csv_aliases,
                    base_dir,
                )
            if method == "sort_values":
                return _sort_symbol(
                    expression,
                    dataframes,
                    pandas_aliases,
                    read_csv_aliases,
                    base_dir,
                )
            if method == "agg":
                return _groupby_symbol(
                    expression,
                    dataframes,
                    pandas_aliases,
                    read_csv_aliases,
                    base_dir,
                )
        _unsupported(expression, "Unsupported DataFrame operation")

    _unsupported(expression, f"Unsupported DataFrame expression: {type(expression).__name__}")


def _read_csv_symbol(
    call: ast.Call,
    line: int,
    base_dir: Path,
) -> DataFrameSymbol:
    if len(call.args) > 1:
        _unsupported(call, "read_csv accepts only one positional path in this frontend")
    keywords = _keywords(call)
    if set(keywords) - {"filepath_or_buffer", "usecols"}:
        _unsupported(call, "Unsupported read_csv option")

    path_node = call.args[0] if call.args else keywords.get("filepath_or_buffer")
    if not isinstance(path_node, ast.Constant) or not isinstance(path_node.value, str):
        _unsupported(call, "read_csv path must be a literal string")
    source_csv = path_node.value
    columns = _csv_header(source_csv, base_dir)
    if "usecols" in keywords:
        usecols = _string_sequence(keywords["usecols"])
        if usecols is None:
            _unsupported(call, "read_csv usecols must be a literal list of column names")
        if columns is not None:
            if not set(usecols).issubset(columns):
                _unsupported(call, "read_csv usecols includes a missing CSV column")
            columns = frozenset(usecols)

    return DataFrameSymbol(
        variable="",
        source_csv=source_csv,
        known_columns=columns,
        defining_line=line,
    )


def _merge_symbol(
    call: ast.Call,
    dataframes: dict[str, DataFrameSymbol],
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
    base_dir: Path,
) -> DataFrameSymbol:
    if not isinstance(call.func, ast.Attribute):
        _unsupported(call, "Malformed merge operation")
    left = _infer_dataframe(
        call.func.value,
        dataframes,
        pandas_aliases,
        read_csv_aliases,
        base_dir,
    )
    if len(call.args) != 1 or not isinstance(call.args[0], ast.Name):
        _unsupported(call, "merge requires one named right-hand DataFrame")
    right_name = call.args[0].id
    if right_name not in dataframes:
        _unsupported(call, f"Unknown merge DataFrame: {right_name}")
    right = dataframes[right_name]

    keywords = _keywords(call)
    if set(keywords) - {"on", "left_on", "right_on", "how", "suffixes", "validate"}:
        _unsupported(call, "Unsupported merge option")
    on_columns = _string_sequence(keywords["on"]) if "on" in keywords else None
    left_keys = _string_sequence(keywords["left_on"]) if "left_on" in keywords else None
    right_keys = _string_sequence(keywords["right_on"]) if "right_on" in keywords else None
    if on_columns is None and (left_keys is None or right_keys is None):
        _unsupported(call, "merge requires literal on or left_on/right_on keys")
    if on_columns == () or left_keys == () or right_keys == ():
        _unsupported(call, "merge keys cannot be empty")
    if on_columns is not None and ("left_on" in keywords or "right_on" in keywords):
        _unsupported(call, "merge cannot combine on with left_on/right_on")
    if left_keys is not None and right_keys is not None and len(left_keys) != len(right_keys):
        _unsupported(call, "merge left_on and right_on must have the same number of columns")

    if "how" in keywords:
        how = _literal_or_unsupported(keywords["how"], call, "merge how must be a literal")
        if not isinstance(how, str) or how not in {"inner", "left", "right", "outer"}:
            _unsupported(call, "Unsupported merge how value")
    if "validate" in keywords:
        validate = _literal_or_unsupported(
            keywords["validate"],
            call,
            "merge validate must be a literal",
        )
        if not isinstance(validate, str) or validate not in {
            "one_to_one",
            "1:1",
            "one_to_many",
            "1:m",
            "many_to_one",
            "m:1",
            "many_to_many",
            "m:m",
        }:
            _unsupported(call, "Unsupported merge validate value")

    keys_left = on_columns if on_columns is not None else left_keys
    keys_right = on_columns if on_columns is not None else right_keys
    assert keys_left is not None and keys_right is not None
    if left.known_columns is not None and not set(keys_left).issubset(left.known_columns):
        _unsupported(call, "merge left key is not a known column")
    if right.known_columns is not None and not set(keys_right).issubset(right.known_columns):
        _unsupported(call, "merge right key is not a known column")

    merged_columns: frozenset[str] | None = None
    if left.known_columns is not None and right.known_columns is not None:
        left_columns = set(left.known_columns)
        right_columns = set(right.known_columns)
        common = left_columns & right_columns
        collapsed_keys = {
            left_key
            for left_key, right_key in zip(keys_left, keys_right)
            if left_key == right_key
        }
        common -= collapsed_keys
        suffixes = ("_x", "_y")
        if "suffixes" in keywords:
            value = _literal_or_unsupported(
                keywords["suffixes"],
                call,
                "merge suffixes must be literal",
            )
            if (
                not isinstance(value, tuple)
                or len(value) != 2
                or any(not isinstance(item, str) for item in value)
            ):
                _unsupported(call, "merge suffixes must be a pair of literal strings")
            suffixes = value
        if common and (not suffixes[0] or not suffixes[1]):
            _unsupported(call, "Overlapping merge columns require non-empty suffixes")
        if common and suffixes[0] == suffixes[1]:
            _unsupported(call, "Overlapping merge columns require distinct suffixes")
        collapsed_right_keys = {
            right_key
            for left_key, right_key in zip(keys_left, keys_right)
            if left_key == right_key
        }
        output = left_columns | (right_columns - collapsed_right_keys)
        for name in common:
            output.discard(name)
            output.add(name + suffixes[0])
            output.add(name + suffixes[1])
        merged_columns = frozenset(output)
    elif "suffixes" in keywords:
        value = _literal_or_unsupported(
            keywords["suffixes"],
            call,
            "merge suffixes must be literal",
        )
        if (
            not isinstance(value, tuple)
            or len(value) != 2
            or any(not isinstance(item, str) or not item for item in value)
            or value[0] == value[1]
        ):
            _unsupported(call, "merge suffixes must be distinct non-empty strings")

    source_csv = left.source_csv if left.source_csv == right.source_csv else None
    return DataFrameSymbol(
        variable="",
        source_csv=source_csv,
        known_columns=merged_columns,
        defining_line=call.lineno,
    )


def _groupby_symbol(
    call: ast.Call,
    dataframes: dict[str, DataFrameSymbol],
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
    base_dir: Path,
) -> DataFrameSymbol:
    if not isinstance(call.func, ast.Attribute) or call.func.attr != "agg":
        _unsupported(call, "Malformed groupby aggregation")
    groupby = call.func.value
    if not isinstance(groupby, ast.Call) or not isinstance(groupby.func, ast.Attribute):
        _unsupported(call, "agg must follow a DataFrame.groupby call")
    if groupby.func.attr != "groupby":
        _unsupported(call, "agg must follow a DataFrame.groupby call")

    source = _infer_dataframe(
        groupby.func.value,
        dataframes,
        pandas_aliases,
        read_csv_aliases,
        base_dir,
    )
    group_keywords = _keywords(groupby)
    if set(group_keywords) - {"by", "as_index"}:
        _unsupported(groupby, "Unsupported groupby option")
    if group_keywords.get("as_index") is None or not (
        isinstance(group_keywords["as_index"], ast.Constant)
        and group_keywords["as_index"].value is False
    ):
        _unsupported(groupby, "groupby aggregation requires as_index=False")
    if len(groupby.args) > 1:
        _unsupported(groupby, "groupby accepts one literal grouping expression")
    if groupby.args and "by" in group_keywords:
        _unsupported(groupby, "groupby keys cannot be specified twice")
    group_node = groupby.args[0] if groupby.args else group_keywords.get("by")
    group_columns = _string_sequence(group_node) if group_node is not None else None
    if group_columns is None:
        _unsupported(groupby, "groupby keys must be literal column names")

    if call.args:
        _unsupported(call, "Aggregation must use named output columns")
    aggregate_columns: set[str] = set()
    for keyword in call.keywords:
        if keyword.arg is None:
            _unsupported(call, "Expanded aggregation keywords are unsupported")
        value = keyword.value
        if (
            not isinstance(value, ast.Tuple)
            or len(value.elts) != 2
            or not all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in value.elts)
        ):
            _unsupported(call, "Aggregations must be named (column, function) pairs")
        input_column = value.elts[0].value
        aggregate_name = value.elts[1].value
        if aggregate_name not in {
            "sum",
            "mean",
            "count",
            "min",
            "max",
            "first",
            "last",
            "nunique",
            "std",
            "var",
        }:
            _unsupported(call, f"Unsupported aggregation function: {aggregate_name}")
        if source.known_columns is not None and input_column not in source.known_columns:
            _unsupported(call, f"Aggregation refers to unknown column: {input_column}")
        aggregate_columns.add(keyword.arg)

    if not aggregate_columns:
        _unsupported(call, "At least one named aggregation is required")
    if source.known_columns is not None and not set(group_columns).issubset(source.known_columns):
        _unsupported(groupby, "groupby refers to an unknown column")

    output_columns = frozenset(set(group_columns) | aggregate_columns)
    return DataFrameSymbol(
        variable="",
        source_csv=source.source_csv,
        known_columns=output_columns,
        defining_line=call.lineno,
    )


def _sort_symbol(
    call: ast.Call,
    dataframes: dict[str, DataFrameSymbol],
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
    base_dir: Path,
) -> DataFrameSymbol:
    if not isinstance(call.func, ast.Attribute):
        _unsupported(call, "Malformed sort_values operation")
    source = _infer_dataframe(
        call.func.value,
        dataframes,
        pandas_aliases,
        read_csv_aliases,
        base_dir,
    )
    keywords = _keywords(call)
    if set(keywords) - {
        "by",
        "ascending",
        "axis",
        "kind",
        "na_position",
        "ignore_index",
    }:
        _unsupported(call, "Unsupported sort_values option")
    if len(call.args) > 1:
        _unsupported(call, "sort_values accepts one positional by argument")
    if call.args and "by" in keywords:
        _unsupported(call, "sort_values by cannot be specified twice")
    by_node = call.args[0] if call.args else keywords.get("by")
    columns = _string_sequence(by_node) if by_node is not None else None
    if columns is None:
        _unsupported(call, "sort_values by must be literal column name(s)")
    if source.known_columns is not None and not set(columns).issubset(source.known_columns):
        _unsupported(call, "sort_values refers to an unknown column")

    for name, value in keywords.items():
        if not _is_literal(value):
            _unsupported(call, f"sort_values {name} must be a literal")
    if "axis" in keywords:
        axis = ast.literal_eval(keywords["axis"])
        if axis not in (0, "index"):
            _unsupported(call, "Only row-wise sort_values is supported")
    if "ascending" in keywords:
        ascending = ast.literal_eval(keywords["ascending"])
        if not isinstance(ascending, (bool, list, tuple)) or (
            isinstance(ascending, (list, tuple))
            and any(not isinstance(value, bool) for value in ascending)
        ):
            _unsupported(call, "sort_values ascending must be a boolean or boolean sequence")

    return DataFrameSymbol(
        variable=source.variable,
        source_csv=source.source_csv,
        known_columns=source.known_columns,
        defining_line=call.lineno,
    )


def _filter_columns(
    condition: ast.expr,
    dataframes: dict[str, DataFrameSymbol],
    expected_dataframe: str,
) -> frozenset[str]:
    columns: set[str] = set()
    saw_comparison = False

    def valid(node: ast.expr) -> bool:
        nonlocal saw_comparison
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (str, int, float, bool, type(None)))
        if isinstance(node, ast.Subscript):
            if (
                not isinstance(node.value, ast.Name)
                or node.value.id != expected_dataframe
                or node.value.id not in dataframes
            ):
                return False
            if not isinstance(node.slice, ast.Constant) or not isinstance(node.slice.value, str):
                return False
            columns.add(node.slice.value)
            return True
        if isinstance(node, ast.Compare):
            allowed = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
            if len(node.ops) != 1 or any(not isinstance(operator, allowed) for operator in node.ops):
                return False
            saw_comparison = True
            return valid(node.left) and all(valid(value) for value in node.comparators)
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, (ast.BitAnd, ast.BitOr)) and valid(node.left) and valid(node.right)
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, ast.Invert) and valid(node.operand)
        return False

    if not valid(condition) or not saw_comparison:
        _unsupported(condition, "Filter must be a recognizable boolean column expression")
    return frozenset(columns)


def _csv_header(
    csv_path: str,
    base_dir: Path,
) -> frozenset[str] | None:
    path = Path(csv_path)
    candidate = path if path.is_absolute() else base_dir / path
    if not candidate.is_file():
        return None
    try:
        with candidate.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), None)
    except (OSError, UnicodeError, csv.Error):
        return None
    if not header or len(set(header)) != len(header):
        return None
    return frozenset(header)


def _is_read_csv(
    call: ast.Call,
    pandas_aliases: set[str],
    read_csv_aliases: set[str],
) -> bool:
    if isinstance(call.func, ast.Name):
        return call.func.id in read_csv_aliases
    return (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "read_csv"
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id in pandas_aliases
    )


def _keywords(call: ast.Call) -> dict[str, ast.expr]:
    result: dict[str, ast.expr] = {}
    for keyword in call.keywords:
        if keyword.arg is None:
            _unsupported(call, "Expanded keyword arguments are unsupported")
        if keyword.arg in result:
            _unsupported(call, f"Repeated keyword argument: {keyword.arg}")
        result[keyword.arg] = keyword.value
    return result


def _string_sequence(node: ast.expr | None) -> tuple[str, ...] | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (node.value,)
    if isinstance(node, (ast.List, ast.Tuple)):
        if all(isinstance(item, ast.Constant) and isinstance(item.value, str) for item in node.elts):
            return tuple(item.value for item in node.elts)
    return None


def _is_literal(node: ast.expr) -> bool:
    try:
        ast.literal_eval(node)
        return True
    except (ValueError, TypeError, SyntaxError):
        return False


def _literal_or_unsupported(node: ast.expr, owner: ast.AST, reason: str) -> object:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        _unsupported(owner, reason)


def _unsupported(node: ast.AST, reason: str) -> None:
    raise _UnsupportedSyntax(reason, node)


def _demo(script_path: Path) -> int:
    source = script_path.read_text(encoding="utf-8")
    program = parse_source(source)
    print("TOKENS")
    for token in tokenize_source(source):
        type_name = tokenize.tok_name.get(token.token_type, str(token.token_type))
        print(f"{token.line}:{token.column} {type_name} {token.text!r}")
    print("\nAST")
    print(ast.dump(program.tree, indent=2))
    print("\nSYMBOL TABLE")
    print(pformat(program.symbols, sort_dicts=True))
    print(f"\nSUPPORTED: {program.supported}")
    if not program.supported:
        print(f"REASON: {program.unsupported_reason}")
        print(f"LINE: {program.unsupported_line}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Print tokens, AST, and DataFrame symbols for a source script."""
    parser = argparse.ArgumentParser(description="Inspect a pandas script frontend")
    parser.add_argument("script", type=Path, help="Python script to inspect")
    args = parser.parse_args(argv)
    return _demo(args.script)


if __name__ == "__main__":
    raise SystemExit(main())
