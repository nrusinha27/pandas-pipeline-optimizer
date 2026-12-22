"""Command-line entry point for the pandas pipeline optimizer."""

from __future__ import annotations

import argparse
from pathlib import Path

from .rewrite import RewriteResult


def optimize_source(source: str) -> RewriteResult:
    """Run the source-to-source optimization pipeline.

    Unsupported or uncertain scripts must return source unchanged.
    """
    raise NotImplementedError("Optimizer pipeline setup step only")


def optimize_file(input_path: str | Path, output_path: str | Path | None = None) -> RewriteResult:
    """Optimize one file and optionally write the rewritten source."""
    source_path = Path(input_path)
    result = optimize_source(source_path.read_text(encoding="utf-8"))
    if output_path is not None:
        Path(output_path).write_text(result.source, encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and optimize a Python source file."""
    parser = argparse.ArgumentParser(description="Optimize a straight-line pandas pipeline")
    parser.add_argument("input", help="Input Python script")
    parser.add_argument("-o", "--output", help="Output Python script")
    args = parser.parse_args(argv)
    optimize_file(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

