"""Tests for safe pandas pipeline source rewrites."""

from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from optimizer.analysis import analyze_columns
from optimizer.cli import main, optimize_source
from optimizer.frontend import parse_source
from optimizer.ir import build_ir
from optimizer.rewrite import rewrite_source


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _snap_csv_files(root: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(root)).replace("\\", "/"): path.read_bytes()
        for path in root.rglob("*.csv")
    }


def _run_script_pair(
    source: str,
    rewritten: str,
    csv_files: dict[str, str],
) -> tuple[tuple[str, dict[str, bytes]], tuple[str, dict[str, bytes]]]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        results = []
        for name, script_text in (("original", source), ("rewritten", rewritten)):
            run_root = root / name
            run_root.mkdir()
            for relative_path, contents in csv_files.items():
                csv_path = run_root / relative_path
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                csv_path.write_text(contents, encoding="utf-8")
            script_path = run_root / "script.py"
            script_path.write_text(script_text, encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=run_root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if completed.returncode:
                raise AssertionError(completed.stderr)
            results.append((completed.stdout, _snap_csv_files(run_root)))
        return results[0], results[1]


def _run_script_outcome_pair(
    source: str,
    rewritten: str,
    csv_files: dict[str, str],
) -> tuple[tuple[int, str, str, dict[str, bytes]], tuple[int, str, str, dict[str, bytes]]]:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        outcomes = []
        for name, script_text in (("original", source), ("rewritten", rewritten)):
            run_root = root / name
            run_root.mkdir()
            for relative_path, contents in csv_files.items():
                csv_path = run_root / relative_path
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                csv_path.write_text(contents, encoding="utf-8")
            script_path = run_root / "script.py"
            script_path.write_text(script_text, encoding="utf-8")
            completed = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=run_root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            outcomes.append(
                (
                    completed.returncode,
                    completed.stdout,
                    completed.stderr,
                    _snap_csv_files(run_root),
                )
            )
        return outcomes[0], outcomes[1]


class RewriteTests(unittest.TestCase):
    def test_example_01_adds_usecols_in_csv_order_and_reports_changes(self):
        source_path = PROJECT_ROOT / "examples" / "01_unused_column.in.py"
        source = source_path.read_text(encoding="utf-8")
        result = optimize_source(source, base_dir=PROJECT_ROOT)

        self.assertTrue(result.changed)
        self.assertIn(
            "pd.read_csv('data/sales.csv', usecols=['name', 'sales'])",
            result.source,
        )
        self.assertEqual(len(result.changes), 1)
        self.assertEqual(result.changes[0].lineno, 3)
        self.assertEqual(result.changes[0].columns_removed, ("region", "year"))
        self.assertIn("not live downstream", result.changes[0].reason)

    def test_example_03_prunes_merge_inputs_in_csv_column_order(self):
        source_path = PROJECT_ROOT / "examples" / "03_merge_unused.in.py"
        result = optimize_source(
            source_path.read_text(encoding="utf-8"),
            base_dir=PROJECT_ROOT,
        )

        self.assertTrue(result.changed)
        self.assertIn(
            "pd.read_csv('data/sales.csv', usecols=['name', 'region', 'sales'])",
            result.source,
        )
        self.assertIn(
            "pd.read_csv('data/regions.csv', usecols=['region'])",
            result.source,
        )
        self.assertEqual(
            [change.columns_removed for change in result.changes],
            [("year",), ("manager",)],
        )

    def test_existing_usecols_are_narrowed_and_reordered_to_csv_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(
                "first,second,third\n1,2,3\n",
                encoding="utf-8",
            )
            source = (
                "import pandas as pd\n"
                "df = pd.read_csv('data.csv', usecols=['third', 'first', 'second'])\n"
                "print(df[['second']])\n"
            )
            result = optimize_source(source, base_dir=root)

        self.assertTrue(result.changed)
        self.assertIn(
            "usecols=['second']",
            result.source,
        )
        self.assertEqual(result.changes[0].columns_removed, ("first", "third"))

    def test_original_and_rewritten_scripts_preserve_stdout_and_csv_bytes(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "selected = df[['name', 'amount']]\n"
            "print(selected)\n"
            "selected.to_csv('result.csv')\n"
        )
        data = "id,name,amount,unused\n1,Ada,10,x\n2,Lin,20,y\n"

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(data, encoding="utf-8")
            optimized = optimize_source(source, base_dir=root)
            self.assertTrue(optimized.changed)

            results: list[tuple[str, dict[str, bytes]]] = []
            for name, script_text in (
                ("original", source),
                ("rewritten", optimized.source),
            ):
                run_root = root / name
                run_root.mkdir()
                (run_root / "data.csv").write_text(data, encoding="utf-8")
                script_path = run_root / "script.py"
                script_path.write_text(script_text, encoding="utf-8")
                completed = subprocess.run(
                    [sys.executable, str(script_path)],
                    cwd=run_root,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                results.append((completed.stdout, _snap_csv_files(run_root)))

        self.assertEqual(results[0], results[1])
        self.assertIn(",name,amount", results[0][1]["result.csv"].decode("utf-8"))
        self.assertIn("0,Ada,10", results[0][1]["result.csv"].decode("utf-8"))

    def test_unsupported_program_returns_original_text_exactly(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data/sales.csv')\n"
            "# preserve this comment and spacing\n"
            "for column in df.columns:\n"
            "    print(column)\n"
        )
        result = optimize_source(source, base_dir=PROJECT_ROOT)
        self.assertFalse(result.changed)
        self.assertEqual(result.source, source)
        self.assertIn("Unsupported", result.reason or "")

    def test_nothing_to_prune_returns_original_text_exactly(self):
        source = (
            "import pandas as pd\n"
            "df=pd.read_csv('data/sales.csv')\n"
            "print(df)\n"
        )
        result = optimize_source(source, base_dir=PROJECT_ROOT)
        self.assertFalse(result.changed)
        self.assertEqual(result.source, source)

    def test_removes_unused_read_csv_and_preserves_output(self):
        source = (
            "import pandas as pd\n"
            "unused = pd.read_csv('data.csv')\n"
            "print()\n"
        )
        data = "first,second\n1,2\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(data, encoding="utf-8")
            result = optimize_source(source, base_dir=root)

        self.assertTrue(result.changed)
        self.assertNotIn("read_csv", result.source)
        self.assertEqual(result.changes[0].action, "dead_code")
        self.assertEqual(result.changes[0].lineno, 2)
        self.assertIn("never used", result.changes[0].reason)
        original_result, rewritten_result = _run_script_pair(
            source,
            result.source,
            {"data.csv": data},
        )
        self.assertEqual(original_result, rewritten_result)

    def test_removes_unused_selection_chain_repeatedly_and_preserves_output(self):
        source = (
            "import pandas as pd\n"
            "unused = pd.read_csv('data.csv')\n"
            "selected = unused[['first']]\n"
            "print()\n"
        )
        data = "first,second\n1,2\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(data, encoding="utf-8")
            result = optimize_source(source, base_dir=root)

        self.assertTrue(result.changed)
        self.assertNotIn("read_csv", result.source)
        self.assertNotIn("selected =", result.source)
        self.assertEqual(
            [change.action for change in result.changes],
            ["dead_code", "dead_code"],
        )
        self.assertTrue(all(change.lineno is not None for change in result.changes))
        original_result, rewritten_result = _run_script_pair(
            source,
            result.source,
            {"data.csv": data},
        )
        self.assertEqual(original_result, rewritten_result)

    def test_removes_only_unused_prior_definition_after_reassignment(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('old.csv')\n"
            "df = pd.read_csv('new.csv')\n"
            "print(df[['value']])\n"
        )
        csv_files = {
            "old.csv": "old,unused\n1,x\n",
            "new.csv": "value,unused\n2,y\n",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, contents in csv_files.items():
                (root / name).write_text(contents, encoding="utf-8")
            result = optimize_source(source, base_dir=root)

        self.assertTrue(result.changed)
        self.assertNotIn("old.csv", result.source)
        self.assertIn("new.csv", result.source)
        self.assertEqual(result.changes[0].action, "dead_code")
        original_result, rewritten_result = _run_script_pair(
            source,
            result.source,
            csv_files,
        )
        self.assertEqual(original_result, rewritten_result)

    def test_missing_csv_selection_chain_stays_exact_and_fails_identically(self):
        source = (
            "import pandas as pd\n"
            "unused = pd.read_csv('missing.csv', usecols=['first'])\n"
            "selected = unused[['first']]\n"
            "print()\n"
        )
        result = optimize_source(source, base_dir=Path.cwd())

        self.assertFalse(result.changed)
        self.assertEqual(result.source, source)
        original_outcome, rewritten_outcome = _run_script_outcome_pair(
            source,
            result.source,
            {},
        )
        self.assertEqual(original_outcome[0], rewritten_outcome[0])
        self.assertEqual(original_outcome[1], rewritten_outcome[1])
        self.assertEqual(
            original_outcome[2].splitlines()[-1],
            rewritten_outcome[2].splitlines()[-1],
        )
        self.assertEqual(original_outcome[3], rewritten_outcome[3])

    def test_example_02_pushes_filter_before_selection_and_preserves_output(self):
        source_path = PROJECT_ROOT / "examples" / "02_late_filter.in.py"
        source = source_path.read_text(encoding="utf-8")
        result = optimize_source(source, base_dir=PROJECT_ROOT)
        self.assertTrue(result.changed)
        self.assertIn("filtered = sales[sales['sales'] > 100]", result.source)
        self.assertIn("[['name', 'sales', 'region']]", result.source)
        self.assertTrue(any(change.action == "filter_pushdown" for change in result.changes))
        self.assertLess(
            result.source.index("filtered ="),
            result.source.index("[['name', 'sales', 'region']]"),
        )

        data = (PROJECT_ROOT / "data" / "sales.csv").read_text(encoding="utf-8")
        original_result, rewritten_result = _run_script_pair(
            source,
            result.source,
            {"data/sales.csv": data},
        )
        self.assertEqual(original_result, rewritten_result)

    def test_filter_is_not_moved_when_intermediate_is_used_twice(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "selected = df[['name', 'sales']]\n"
            "filtered = selected[selected['sales'] > 1]\n"
            "print(selected)\n"
            "print(filtered)\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(
                "name,sales,unused\nAda,1,x\nLin,2,y\n",
                encoding="utf-8",
            )
            result = optimize_source(source, base_dir=root)
        self.assertFalse(any(change.action == "filter_pushdown" for change in result.changes))
        self.assertLess(result.source.index("selected ="), result.source.index("filtered ="))

    def test_filter_is_not_moved_before_unstable_sort(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "ordered = df.sort_values('rank')\n"
            "filtered = ordered[ordered['keep'] > 0]\n"
            "print(filtered)\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(
                "rank,keep\n2,1\n1,1\n",
                encoding="utf-8",
            )
            result = optimize_source(source, base_dir=root)
        self.assertFalse(any(change.action == "filter_pushdown" for change in result.changes))

    def test_filter_is_not_moved_before_stable_sort_with_ignore_index(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "ordered = df.sort_values('rank', kind='stable', ignore_index=True)\n"
            "filtered = ordered[ordered['keep'] > 0]\n"
            "print(filtered)\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(
                "rank,keep\n2,1\n1,1\n",
                encoding="utf-8",
            )
            result = optimize_source(source, base_dir=root)
        self.assertFalse(any(change.action == "filter_pushdown" for change in result.changes))

    def test_filter_moves_before_stable_sort_and_preserves_output(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "ordered = df.sort_values('rank', kind='stable')\n"
            "filtered = ordered[ordered['keep'] > 0]\n"
            "print(filtered)\n"
            "filtered.to_csv('result.csv')\n"
        )
        data = "rank,keep,name\n2,1,Ada\n1,0,Lin\n2,1,Sam\n"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text(data, encoding="utf-8")
            result = optimize_source(source, base_dir=root)
        self.assertTrue(any(change.action == "filter_pushdown" for change in result.changes))
        original_result, rewritten_result = _run_script_pair(
            source,
            result.source,
            {"data.csv": data},
        )
        self.assertEqual(original_result, rewritten_result)

    def test_filter_is_not_moved_across_merge_or_groupby(self):
        source = (
            "import pandas as pd\n"
            "left = pd.read_csv('left.csv')\n"
            "right = pd.read_csv('right.csv')\n"
            "merged = left.merge(right, on='id')\n"
            "filtered_merge = merged[merged['value'] > 0]\n"
            "grouped = left.groupby('kind').agg({'value': 'sum'})\n"
            "filtered_group = grouped[grouped['value'] > 0]\n"
            "print(filtered_merge)\n"
            "print(filtered_group)\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "left.csv").write_text(
                "id,kind,value\n1,a,2\n2,b,-1\n",
                encoding="utf-8",
            )
            (root / "right.csv").write_text(
                "id,label\n1,x\n2,y\n",
                encoding="utf-8",
            )
            result = optimize_source(source, base_dir=root)
        self.assertFalse(any(change.action == "filter_pushdown" for change in result.changes))
        self.assertLess(
            result.source.index("merged ="),
            result.source.index("filtered_merge ="),
        )
        self.assertLess(
            result.source.index("grouped ="),
            result.source.index("filtered_group ="),
        )

    def test_cli_writes_separate_output_and_prints_change_list(self):
        source_path = PROJECT_ROOT / "examples" / "01_unused_column.in.py"
        original = source_path.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "optimized.py"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result_code = main([str(source_path), "-o", str(output_path)])

            self.assertEqual(result_code, 0)
            self.assertTrue(output_path.is_file())
            self.assertEqual(source_path.read_text(encoding="utf-8"), original)
            self.assertIn("line 3", output.getvalue())
            self.assertIn("removed [region, year]", output.getvalue())

    def test_cli_reports_filter_move_line_and_reason(self):
        source_path = PROJECT_ROOT / "examples" / "02_late_filter.in.py"
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "optimized.py"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result_code = main([str(source_path), "-o", str(output_path)])

        self.assertEqual(result_code, 0)
        self.assertIn("line 5: moved filter earlier", output.getvalue())
        self.assertIn("predicate columns exist in the source", output.getvalue())

    def test_cli_reports_dead_code_line_and_reason(self):
        source = (
            "import pandas as pd\n"
            "unused = pd.read_csv('data/sales.csv')\n"
            "print()\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            input_path = Path(temporary) / "input.py"
            output_path = Path(temporary) / "optimized.py"
            input_path.write_text(source, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result_code = main([str(input_path), "-o", str(output_path)])

        self.assertEqual(result_code, 0)
        self.assertIn("line 2: removed unused DataFrame assignment", output.getvalue())
        self.assertIn("never used later", output.getvalue())

    def test_optimize_file_rejects_output_equal_to_input(self):
        source_path = PROJECT_ROOT / "examples" / "01_unused_column.in.py"
        original = source_path.read_text(encoding="utf-8")
        from optimizer.cli import optimize_file

        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            optimize_file(source_path, source_path)
        self.assertEqual(source_path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
