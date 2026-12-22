"""Streamlit demo for the Pandas Pipeline Optimizer."""

from __future__ import annotations

import ast
import difflib
import shutil
import subprocess
import sys
import tempfile
import tokenize
from pathlib import Path

import pandas as pd
import streamlit as st

from optimizer.analysis import AnalysisResult, analyze_columns
from optimizer.frontend import ParsedProgram, TokenInfo, parse_source, tokenize_source
from optimizer.graph import build_data_flow_dot
from optimizer.ir import IRProgram, build_ir
from optimizer.rewrite import RewriteResult, rewrite_source
from optimizer.warnings_check import check_slow_patterns


PROJECT_ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_PATH = PROJECT_ROOT / "results.csv"
PASTE_OPTION = "Paste your own script"
EXAMPLE_INPUTS = {
    path.name: path for path in sorted(EXAMPLES_DIR.glob("*.in.py"))
}


def _column_text(columns: frozenset[str] | None) -> str:
    if columns is None:
        return "unknown / all columns"
    return ", ".join(sorted(columns)) or "(none)"


def _token_rows(tokens: list[TokenInfo]) -> list[dict[str, object]]:
    return [
        {
            "Type": tokenize.tok_name.get(token.token_type, str(token.token_type)),
            "Text": token.text,
            "Line": token.line,
            "Column": token.column,
        }
        for token in tokens
    ]


def _symbol_rows(parsed: ParsedProgram) -> list[dict[str, object]]:
    return [
        {
            "Variable": symbol.variable,
            "Source CSV": symbol.source_csv or "(unknown)",
            "Known columns": _column_text(symbol.known_columns),
            "Defined at line": symbol.defining_line,
        }
        for symbol in sorted(
            parsed.symbols.dataframes.values(),
            key=lambda item: item.variable,
        )
    ]


def _ir_rows(program: IRProgram) -> list[dict[str, object]]:
    rows = []
    for operation in program.operations:
        rows.append(
            {
                "Line": operation.lineno,
                "Operation": operation.kind.value,
                "Result": operation.result or "(output)",
                "Inputs": ", ".join(operation.inputs) or "(none)",
                "Reads": _column_text(operation.read_columns),
                "Output columns": _column_text(operation.columns),
                "Arguments": repr(operation.arguments),
            }
        )
    return rows


def _analysis_rows(analysis: AnalysisResult) -> list[dict[str, object]]:
    return [
        {
            "Read CSV definition": usage.definition.label,
            "Source CSV": usage.source_csv or "(unknown)",
            "Needed columns": _column_text(usage.needed_columns),
            "Unused columns": _column_text(usage.unused_columns),
            "Pruning safe": usage.pruning_safe,
            "DataFrame unused": usage.unused,
        }
        for usage in analysis.read_csv_usage
    ]


def _missing_csv_paths(parsed: ParsedProgram) -> list[str]:
    missing: set[str] = set()
    for symbol in parsed.symbols.dataframes.values():
        if not symbol.source_csv:
            continue
        path = Path(symbol.source_csv)
        resolved = path if path.is_absolute() else parsed.base_dir / path
        if not resolved.is_file():
            missing.add(symbol.source_csv)
    return sorted(missing)


def _snapshot_csvs(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)).replace("\\", "/"): path.read_bytes()
        for path in root.rglob("*.csv")
    }


def _run_bundled_script(source: str) -> tuple[str, dict[str, bytes | None]]:
    """Run trusted bundled-example text in an isolated temporary directory."""
    with tempfile.TemporaryDirectory(prefix="optimizer_demo_") as folder:
        work_dir = Path(folder)
        shutil.copytree(DATA_DIR, work_dir / "data")
        before = _snapshot_csvs(work_dir)
        script_path = work_dir / "example.py"
        script_path.write_text(source, encoding="utf-8")
        completed = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if completed.returncode != 0:
            details = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"Bundled example exited with code {completed.returncode}.\n{details}"
            )
        after = _snapshot_csvs(work_dir)
        changed_csvs = {
            name: after.get(name)
            for name in sorted(set(before) | set(after))
            if before.get(name) != after.get(name)
        }
        return completed.stdout, changed_csvs


def _compare_bundled_example(
    example_path: Path,
    optimized_source: str,
) -> tuple[bool, str]:
    """Compare a bundled input example with its optimized form."""
    if example_path.resolve() not in {
        path.resolve() for path in EXAMPLE_INPUTS.values()
    }:
        raise ValueError("Only a bundled example input can be run and compared.")
    original_source = example_path.read_text(encoding="utf-8")
    original_stdout, original_csvs = _run_bundled_script(original_source)
    optimized_stdout, optimized_csvs = _run_bundled_script(optimized_source)
    if original_stdout == optimized_stdout and original_csvs == optimized_csvs:
        return True, "Printed output and all changed CSV files are identical."

    differences: list[str] = []
    if original_stdout != optimized_stdout:
        differences.append(
            "Printed output differs:\n"
            + "".join(
                difflib.unified_diff(
                    original_stdout.splitlines(keepends=True),
                    optimized_stdout.splitlines(keepends=True),
                    fromfile="original stdout",
                    tofile="optimized stdout",
                )
            )
        )
    for name in sorted(set(original_csvs) | set(optimized_csvs)):
        original_bytes = original_csvs.get(name)
        optimized_bytes = optimized_csvs.get(name)
        if original_bytes == optimized_bytes:
            continue
        original_text = (
            original_bytes.decode("utf-8", errors="replace")
            if original_bytes is not None
            else "(file missing)"
        )
        optimized_text = (
            optimized_bytes.decode("utf-8", errors="replace")
            if optimized_bytes is not None
            else "(file missing)"
        )
        differences.append(
            f"CSV {name} differs:\n"
            + "".join(
                difflib.unified_diff(
                    original_text.splitlines(keepends=True),
                    optimized_text.splitlines(keepends=True),
                    fromfile=f"original {name}",
                    tofile=f"optimized {name}",
                )
            )
        )
    return False, "\n\n".join(differences)


def _show_benchmark() -> None:
    st.subheader("Benchmark results")
    if not RESULTS_PATH.is_file():
        st.info("No results.csv is present yet. Run `python benchmark.py` first.")
        return
    try:
        results = pd.read_csv(RESULTS_PATH)
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"Could not read results.csv: {error}")
        return
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.caption(f"Loaded from {RESULTS_PATH.name}")


def main() -> None:
    st.set_page_config(
        page_title="Pandas Pipeline Optimizer",
        page_icon="🐼",
        layout="wide",
    )
    st.title("Pandas Pipeline Optimizer")
    st.caption(
        "Analyze supported straight-line pandas scripts. Pasted code is parsed "
        "and analyzed only; it is never executed."
    )

    choices = [*EXAMPLE_INPUTS, PASTE_OPTION]
    selection = st.selectbox("Choose a bundled example or paste a script", choices)
    example_path = EXAMPLE_INPUTS.get(selection)
    if example_path is not None:
        source = example_path.read_text(encoding="utf-8")
        st.caption(
            f"Using `{example_path.name}`. Relative CSV paths resolve from the project folder."
        )
    else:
        source = st.text_area(
            "Paste Python source",
            height=220,
            placeholder=(
                "import pandas as pd\n"
                "df = pd.read_csv('data/sales.csv')\n"
                "..."
            ),
            key="pasted_source",
        )
        st.caption("Relative CSV paths resolve from the project folder.")

    try:
        tokens = tokenize_source(source)
    except (tokenize.TokenError, IndentationError, SyntaxError) as error:
        tokens = []
        token_error = str(error)
    else:
        token_error = None

    try:
        slow_warnings = check_slow_patterns(source)
    except SyntaxError:
        slow_warnings = []

    parsed: ParsedProgram | None = None
    program: IRProgram | None = None
    analysis: AnalysisResult | None = None
    result: RewriteResult | None = None
    syntax_error: SyntaxError | None = None
    if source.strip():
        try:
            parsed = parse_source(source, base_dir=PROJECT_ROOT)
            program = build_ir(parsed)
            analysis = analyze_columns(program)
            result = rewrite_source(
                source,
                program,
                analysis,
                base_dir=PROJECT_ROOT,
            )
        except SyntaxError as error:
            syntax_error = error

    optimized_source = result.source if result is not None else source
    original_column, optimized_column = st.columns(2)
    with original_column:
        st.subheader("Original code")
        st.code(source or "# Paste a script to analyze.", language="python")
    with optimized_column:
        st.subheader("Optimized code")
        st.code(optimized_source or "# No source to optimize.", language="python")

    if syntax_error is not None:
        location = f"line {syntax_error.lineno}" if syntax_error.lineno else "unknown line"
        if syntax_error.offset is not None:
            location += f", column {syntax_error.offset}"
        st.error(f"Syntax error at {location}: {syntax_error.msg}")
    elif token_error is not None:
        st.error(f"Could not tokenize the source: {token_error}")

    if slow_warnings:
        st.subheader("Slow-pattern warnings")
        for warning in slow_warnings:
            st.warning(
                f"Line {warning.lineno}: {warning.message} "
                f"Suggestion: {warning.suggestion}"
            )

    if parsed is not None and program is not None and result is not None:
        missing_csvs = _missing_csv_paths(parsed)
        if missing_csvs:
            st.warning(
                "Could not find these CSV file(s) relative to the project folder: "
                + ", ".join(missing_csvs)
                + ". Their schemas are unknown, so related pruning may be skipped."
            )
        if not parsed.supported:
            line = (
                f" at line {parsed.unsupported_line}"
                if parsed.unsupported_line is not None
                else ""
            )
            st.warning(
                f"Unsupported input{line}: "
                f"{parsed.unsupported_reason or 'the frontend could not analyze it'}"
            )
        if result.changes:
            st.subheader("Applied changes")
            for change in result.changes:
                st.markdown(
                    f"- **Line {change.lineno}** — {change.reason}"
                )
        else:
            st.info(
                "No changes made: "
                + (result.reason or "the optimizer found no safe rewrite.")
            )

    if example_path is not None:
        if st.button("Run and compare outputs", type="primary"):
            if result is None:
                st.error("Fix the syntax error before comparing this example.")
            else:
                try:
                    identical, comparison = _compare_bundled_example(
                        example_path,
                        result.source,
                    )
                except (OSError, RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
                    st.error(f"Could not compare the bundled example: {error}")
                else:
                    if identical:
                        st.success(comparison)
                    else:
                        st.error("Original and optimized example outputs differ.")
                        st.code(comparison, language="diff")
    else:
        st.button(
            "Run and compare outputs",
            disabled=True,
            help="Execution is restricted to bundled examples; pasted code is never run.",
        )
        st.caption("Output comparison is available only for bundled examples.")

    (
        token_tab,
        ast_tab,
        symbol_tab,
        ir_tab,
        analysis_tab,
        graph_tab,
        benchmark_tab,
    ) = st.tabs(
        [
            "Tokens",
            "AST",
            "Symbol table",
            "IR",
            "Column analysis",
            "Data-flow graph",
            "Benchmark",
        ]
    )
    with token_tab:
        if token_error is not None:
            st.error(f"Tokenization failed: {token_error}")
        elif tokens:
            st.dataframe(
                pd.DataFrame(_token_rows(tokens)),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No tokens to display.")

    with ast_tab:
        if parsed is None:
            st.info("A syntactically valid script is required to show its AST.")
        else:
            st.code(ast.dump(parsed.tree, indent=2, include_attributes=False), language="text")

    with symbol_tab:
        if parsed is None:
            st.info("A syntactically valid script is required to build the symbol table.")
        else:
            rows = _symbol_rows(parsed)
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No DataFrame variables were found.")
            if not parsed.symbols.supported:
                st.warning(parsed.symbols.unsupported_reason or "Unsupported syntax.")

    with ir_tab:
        if program is None:
            st.info("A syntactically valid script is required to build IR.")
        elif not program.supported:
            st.warning(program.unsupported_reason or "The program is unsupported.")
        elif program.operations:
            st.dataframe(
                pd.DataFrame(_ir_rows(program)),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No pipeline operations were found.")

    with analysis_tab:
        if analysis is None:
            st.info("A syntactically valid script is required for column analysis.")
        elif not analysis.supported:
            st.warning(analysis.unsupported_reason or "Analysis is unsupported.")
        elif analysis.read_csv_usage:
            st.dataframe(
                pd.DataFrame(_analysis_rows(analysis)),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No read_csv operations were analyzed.")

    with graph_tab:
        if parsed is None or program is None or analysis is None:
            st.info("A syntactically valid script is required to build its data-flow graph.")
        else:
            original_graph_column, optimized_graph_column = st.columns(2)
            with original_graph_column:
                st.subheader("Original code graph")
                st.graphviz_chart(
                    build_data_flow_dot(program, analysis),
                    use_container_width=True,
                )
            with optimized_graph_column:
                st.subheader("Optimized code graph")
                try:
                    optimized_parsed = parse_source(
                        optimized_source,
                        base_dir=PROJECT_ROOT,
                    )
                except SyntaxError as error:
                    st.error(f"Could not parse optimized source: {error}")
                else:
                    optimized_program = build_ir(optimized_parsed)
                    optimized_analysis = analyze_columns(optimized_program)
                    st.graphviz_chart(
                        build_data_flow_dot(
                            optimized_program,
                            optimized_analysis,
                        ),
                        use_container_width=True,
                    )

    with benchmark_tab:
        _show_benchmark()


if __name__ == "__main__":
    main()
