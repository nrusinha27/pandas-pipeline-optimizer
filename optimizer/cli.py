"""Command-line entry point for the pandas pipeline optimizer."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import analyze_columns
from .frontend import parse_source
from .warnings_check import SlowPatternWarning, check_slow_patterns
from .ir import build_ir
from .rewrite import RewriteResult, rewrite_source


def optimize_source(
    source: str,
    base_dir: str | Path | None = None,
) -> RewriteResult:
    """Run frontend, IR, liveness, filter pushdown, dead-code removal, and pruning."""
    parsed = parse_source(source, base_dir=base_dir)
    ir = build_ir(parsed)
    analysis = analyze_columns(ir)
    return rewrite_source(source, ir, analysis, base_dir=parsed.base_dir)


def optimize_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> RewriteResult:
    """Optimize one file and optionally write to a distinct output file."""
    source_path = Path(input_path)
    destination_path = Path(output_path) if output_path is not None else None
    if destination_path is not None:
        _ensure_distinct_paths(source_path, destination_path)

    source = source_path.read_text(encoding="utf-8")
    result = optimize_source(source, base_dir=Path.cwd())
    if destination_path is not None:
        destination_path.write_text(result.source, encoding="utf-8")
    return result


def _ensure_distinct_paths(input_path: Path, output_path: Path) -> None:
    input_resolved = input_path.resolve()
    output_resolved = output_path.resolve()
    if input_resolved == output_resolved:
        raise ValueError("The output file must not overwrite the input file.")
    if input_path.exists() and output_path.exists() and input_path.samefile(output_path):
        raise ValueError("The output file must not overwrite the input file.")


def _print_result(result: RewriteResult, output_path: Path) -> None:
    if result.changes:
        print("Changes:")
        for change in result.changes:
            if change.action == "filter_pushdown":
                print(f"  line {change.lineno}: moved filter earlier ({change.reason})")
            elif change.action == "dead_code":
                print(
                    f"  line {change.lineno}: removed unused DataFrame assignment "
                    f"({change.reason})"
                )
            else:
                removed = ", ".join(change.columns_removed)
                print(
                    f"  line {change.lineno}: removed [{removed}] from "
                    f"{change.source_csv} ({change.reason})"
                )
    else:
        print(f"No changes: {result.reason or 'no safe rewrite applied.'}")
    print(f"Wrote {output_path}")


def _print_slow_pattern_warnings(
    warnings: list[SlowPatternWarning],
) -> None:
    if not warnings:
        return
    print("Slow-pattern warnings:")
    for warning in warnings:
        print(f"  line {warning.lineno}: {warning.message}")
        print(f"    Suggestion: {warning.suggestion}")


def main(argv: list[str] | None = None) -> int:
    """Optimize an input script and write it to a required separate output."""
    parser = argparse.ArgumentParser(description="Optimize a straight-line pandas pipeline")
    parser.add_argument("input", type=Path, help="Input Python script")
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output Python script (must differ from input)",
    )
    args = parser.parse_args(argv)
    try:
        result = optimize_file(args.input, args.output)
    except ValueError as error:
        parser.error(str(error))
    _print_result(result, args.output)
    warnings = check_slow_patterns(args.input.read_text(encoding="utf-8"))
    _print_slow_pattern_warnings(warnings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
