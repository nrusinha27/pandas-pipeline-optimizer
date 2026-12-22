"""Run example input and expected scripts and compare their visible results."""

from __future__ import annotations

import difflib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = PROJECT_ROOT / "examples"


def copy_project(destination: Path) -> None:
    """Copy the project into a fresh temporary directory."""
    shutil.copytree(
        PROJECT_ROOT,
        destination,
        ignore=shutil.ignore_patterns("__pycache__", "*.py[cod]", ".pytest_cache"),
    )


def snapshot_csv_files(root: Path) -> dict[str, bytes]:
    """Read CSV files under root before and after a script runs."""
    return {
        str(path.relative_to(root)).replace("\\", "/"): path.read_bytes()
        for path in root.rglob("*.csv")
    }


def run_script(project_copy: Path, script: Path) -> tuple[str, dict[str, bytes | None]]:
    """Run one script from a project-copy root and snapshot printed output/CSV state."""
    before = snapshot_csv_files(project_copy)
    completed = subprocess.run(
        [sys.executable, str(script)],
        cwd=project_copy,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    after = snapshot_csv_files(project_copy)

    changed_csv: dict[str, bytes | None] = {}
    for name in sorted(set(before) | set(after)):
        if before.get(name) != after.get(name):
            changed_csv[name] = after.get(name)
    if completed.returncode != 0:
        raise RuntimeError(
            f"script exited with code {completed.returncode}\n"
            f"{completed.stderr.strip() or completed.stdout.strip()}"
        )

    return completed.stdout, changed_csv


def text_difference(actual: str, expected: str) -> str:
    """Format a readable line-by-line difference."""
    actual_lines = actual.splitlines(keepends=True)
    expected_lines = expected.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            expected_lines,
            actual_lines,
            fromfile="expected",
            tofile="input",
        )
    )


def csv_difference(
    input_csv: dict[str, bytes | None],
    expected_csv: dict[str, bytes | None],
) -> str:
    """Format changed or removed/added CSV differences."""
    lines: list[str] = []
    names = sorted(set(input_csv) | set(expected_csv))
    for name in names:
        input_value = input_csv.get(name)
        expected_value = expected_csv.get(name)
        if input_value == expected_value:
            continue
        lines.append(f"CSV {name}:")
        if input_value is None:
            lines.append("- (file missing)")
        else:
            lines.append(input_value.decode("utf-8", errors="replace").rstrip())
        if expected_value is None:
            lines.append("+ (file missing)")
        else:
            lines.append(expected_value.decode("utf-8", errors="replace").rstrip())
    return "\n".join(lines)


def check_pair(input_script: Path, expected_script: Path) -> tuple[bool, str]:
    """Check one input/expected pair in its own two fresh project copies."""
    with tempfile.TemporaryDirectory(prefix="pandas_optimizer_input_") as input_dir:
        input_project = Path(input_dir) / "project"
        copy_project(input_project)
        input_stdout, input_csv = run_script(
            input_project,
            input_project / "examples" / input_script.name,
        )

    with tempfile.TemporaryDirectory(prefix="pandas_optimizer_expected_") as expected_dir:
        expected_project = Path(expected_dir) / "project"
        copy_project(expected_project)
        expected_stdout, expected_csv = run_script(
            expected_project,
            expected_project / "examples" / expected_script.name,
        )

    differences: list[str] = []
    if input_stdout != expected_stdout:
        differences.append(
            "Printed output differs:\n"
            + (text_difference(input_stdout, expected_stdout) or "No text diff available")
        )

    csv_diff = csv_difference(input_csv, expected_csv)
    if csv_diff:
        differences.append("CSV output differs:\n" + csv_diff)

    return not differences, "\n\n".join(differences)


def main() -> int:
    """Run all example pairs and print PASS or FAIL."""
    input_scripts = sorted(EXAMPLES_DIR.glob("*.in.py"))
    expected_scripts = {
        path.name.replace(".out.py", ".in.py"): path
        for path in sorted(EXAMPLES_DIR.glob("*.out.py"))
    }

    failures = 0
    for input_script in input_scripts:
        expected_script = expected_scripts.get(input_script.name)
        if expected_script is None:
            print(f"FAIL {input_script.name}: missing expected script")
            failures += 1
            continue

        pair_name = input_script.name.replace(".in.py", "")
        try:
            passed, difference = check_pair(input_script, expected_script)
        except Exception as error:
            print(f"FAIL {pair_name}: {error}")
            failures += 1
            continue

        if passed:
            print(f"PASS {pair_name}")
        else:
            print(f"FAIL {pair_name}")
            print(difference)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
