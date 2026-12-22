"""Tests for backward column liveness and read_csv pruning reports."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from optimizer.analysis import (
    DataFrameDefinition,
    analyze_columns,
    format_analysis_table,
)
from optimizer.frontend import parse_source
from optimizer.ir import build_ir


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AnalysisTests(unittest.TestCase):
    def test_example_02_tracks_filter_and_output_columns(self):
        source_path = PROJECT_ROOT / "examples" / "02_late_filter.in.py"
        result = analyze_columns(
            build_ir(
                parse_source(
                    source_path.read_text(encoding="utf-8"),
                    base_dir=PROJECT_ROOT,
                )
            )
        )
        usage = result.read_csv_usage[0]
        self.assertEqual(usage.needed_columns, frozenset({"name", "sales", "region"}))
        self.assertEqual(usage.unused_columns, frozenset({"year"}))
        self.assertTrue(usage.pruning_safe)
        self.assertFalse(usage.unused)

    def test_filter_and_sort_add_read_columns_to_later_demand(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("a,b,c,extra\n1,2,3,4\n", encoding="utf-8")
            source = (
                "import pandas as pd\n"
                "df = pd.read_csv('data.csv')\n"
                "filtered = df[df['a'] > 0]\n"
                "sorted_df = filtered.sort_values('b')\n"
                "print(sorted_df[['c']])\n"
            )
            result = analyze_columns(build_ir(parse_source(source, base_dir=root)))

        self.assertEqual(
            result.read_csv_usage[0].needed_columns,
            frozenset({"a", "b", "c"}),
        )
        self.assertEqual(result.read_csv_usage[0].unused_columns, frozenset({"extra"}))

    def test_groupby_requires_every_group_and_aggregation_input(self):
        source_path = PROJECT_ROOT / "examples" / "04_groupby_sort.in.py"
        result = analyze_columns(
            build_ir(
                parse_source(
                    source_path.read_text(encoding="utf-8"),
                    base_dir=PROJECT_ROOT,
                )
            )
        )
        self.assertEqual(
            result.read_csv_usage[0].needed_columns,
            frozenset({"region", "sales"}),
        )
        self.assertEqual(
            result.read_csv_usage[0].unused_columns,
            frozenset({"name", "year"}),
        )

    def test_reassigned_variable_definitions_remain_independent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first.csv").write_text("first,spare\n1,2\n", encoding="utf-8")
            (root / "second.csv").write_text("second,other\n3,4\n", encoding="utf-8")
            source = (
                "import pandas as pd\n"
                "df = pd.read_csv('first.csv')\n"
                "df = df[['first']]\n"
                "df = pd.read_csv('second.csv')\n"
                "print(df)\n"
            )
            result = analyze_columns(build_ir(parse_source(source, base_dir=root)))

        self.assertEqual(len(result.read_csv_usage), 2)
        self.assertEqual(result.read_csv_usage[0].needed_columns, frozenset({"first"}))
        self.assertEqual(
            result.read_csv_usage[0].unused_columns,
            frozenset({"spare"}),
        )
        self.assertEqual(
            result.read_csv_usage[1].needed_columns,
            frozenset({"second", "other"}),
        )
        self.assertEqual(
            result.used_columns_by_definition[DataFrameDefinition("df", 0)],
            frozenset({"first"}),
        )
        self.assertEqual(
            result.used_columns_by_definition[DataFrameDefinition("df", 2)],
            frozenset({"second", "other"}),
        )

    def test_merge_retains_shared_suffix_source_in_both_csvs_and_matches_pandas(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            left_path = root / "left.csv"
            right_path = root / "right.csv"
            left_path.write_text(
                "id,shared,left_only\n1,A,10\n2,B,20\n",
                encoding="utf-8",
            )
            right_path.write_text(
                "id,shared,right_only\n1,X,100\n2,Y,200\n",
                encoding="utf-8",
            )
            source = (
                "import pandas as pd\n"
                "left = pd.read_csv('left.csv')\n"
                "right = pd.read_csv('right.csv')\n"
                "joined = left.merge(right, on='id')\n"
                "print(joined[['shared_x']])\n"
            )
            analysis = analyze_columns(
                build_ir(parse_source(source, base_dir=root))
            )

            usage_by_csv = {
                Path(usage.source_csv or "").name: usage
                for usage in analysis.read_csv_usage
            }
            left_usage = usage_by_csv["left.csv"]
            right_usage = usage_by_csv["right.csv"]
            self.assertEqual(
                left_usage.needed_columns,
                frozenset({"id", "shared"}),
            )
            self.assertEqual(
                right_usage.needed_columns,
                frozenset({"id", "shared"}),
            )

            without_pruning = pd.read_csv(left_path).merge(
                pd.read_csv(right_path),
                on="id",
            )[["shared_x"]]
            with_pruning = pd.read_csv(
                left_path,
                usecols=sorted(left_usage.needed_columns or ()),
            ).merge(
                pd.read_csv(
                    right_path,
                    usecols=sorted(right_usage.needed_columns or ()),
                ),
                on="id",
            )[["shared_x"]]

        pd.testing.assert_frame_equal(with_pruning, without_pruning)

    def test_unknown_schema_keeps_everything_and_disables_pruning(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = (
                "import pandas as pd\n"
                "df = pd.read_csv('missing.csv')\n"
                "print(df)\n"
            )
            result = analyze_columns(
                build_ir(parse_source(source, base_dir=temporary))
            )

        usage = result.read_csv_usage[0]
        self.assertIsNone(usage.needed_columns)
        self.assertIsNone(usage.unused_columns)
        self.assertFalse(usage.pruning_safe)
        self.assertFalse(usage.unused)

    def test_unused_dataframe_is_reported_but_not_marked_safe_to_prune(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "unused.csv").write_text("u,v\n1,2\n", encoding="utf-8")
            (root / "used.csv").write_text("x,y\n3,4\n", encoding="utf-8")
            source = (
                "import pandas as pd\n"
                "unused = pd.read_csv('unused.csv')\n"
                "used = pd.read_csv('used.csv')\n"
                "print(used)\n"
            )
            result = analyze_columns(build_ir(parse_source(source, base_dir=root)))

        unused = result.read_csv_usage[0]
        self.assertTrue(unused.unused)
        self.assertEqual(unused.needed_columns, frozenset())
        self.assertEqual(unused.unused_columns, frozenset({"u", "v"}))
        self.assertFalse(unused.pruning_safe)
        self.assertFalse(result.read_csv_usage[1].unused)

    def test_to_csv_columns_are_the_read_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("a,b,c\n1,2,3\n", encoding="utf-8")
            source = (
                "import pandas as pd\n"
                "df = pd.read_csv('data.csv')\n"
                "df.to_csv('out.csv', columns=['b'])\n"
            )
            result = analyze_columns(build_ir(parse_source(source, base_dir=root)))

        self.assertEqual(result.read_csv_usage[0].needed_columns, frozenset({"b"}))

    def test_command_formatter_reports_pruning_decisions(self):
        source_path = PROJECT_ROOT / "examples" / "02_late_filter.in.py"
        result = analyze_columns(
            build_ir(
                parse_source(
                    source_path.read_text(encoding="utf-8"),
                    base_dir=PROJECT_ROOT,
                )
            )
        )
        table = format_analysis_table(result)
        self.assertIn("sales@1", table)
        self.assertIn("{name, region, sales}", table)
        self.assertIn("{year}", table)
        self.assertIn("yes", table)


if __name__ == "__main__":
    unittest.main()
