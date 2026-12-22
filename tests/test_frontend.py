"""Tests for tokenization, parsing, and DataFrame symbol collection."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from optimizer.frontend import (
    DataFrameSymbol,
    build_ast,
    build_symbol_table,
    parse_source,
    tokenize_source,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FrontendTests(unittest.TestCase):
    def test_all_six_example_pairs_are_classified(self):
        expected_support = {
            "01_unused_column.in.py": True,
            "02_late_filter.in.py": True,
            "03_merge_unused.in.py": True,
            "04_groupby_sort.in.py": True,
            "05_unsupported_loop.in.py": False,
            "06_whole_dataframe.in.py": True,
        }
        for filename, supported in expected_support.items():
            input_path = PROJECT_ROOT / "examples" / filename
            expected_path = input_path.with_name(filename.replace(".in.py", ".out.py"))
            for path in (input_path, expected_path):
                with self.subTest(script=path.name):
                    program = parse_source(
                        path.read_text(encoding="utf-8"),
                        base_dir=PROJECT_ROOT,
                    )
                    self.assertEqual(program.supported, supported)
                    if not supported:
                        self.assertIsNotNone(program.unsupported_reason)
                        self.assertIsNotNone(program.unsupported_line)

    def test_tokenizer_reports_type_text_and_source_location(self):
        tokens = tokenize_source("df = 1\n")
        name = next(token for token in tokens if token.text == "df")
        self.assertEqual(name.line, 1)
        self.assertEqual(name.column, 0)
        self.assertIsInstance(name.token_type, int)

    def test_build_ast_does_not_execute_script(self):
        with tempfile.TemporaryDirectory() as temporary:
            marker = Path(temporary) / "executed"
            source = f"open({str(marker)!r}, 'w').write('bad')"
            tree = build_ast(source)
            self.assertEqual(tree.body[0].lineno, 1)
            self.assertFalse(marker.exists())

    def test_reassigned_variable_replaces_symbol_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            (root / "second.csv").write_text("x,y\n3,4\n", encoding="utf-8")
            source = (
                "import pandas as pd\n"
                "frame = pd.read_csv('first.csv')\n"
                "frame = pd.read_csv('second.csv')\n"
            )
            symbol_table = build_symbol_table(source, root)

        self.assertTrue(symbol_table.supported)
        frame = symbol_table.dataframes["frame"]
        self.assertEqual(frame.source_csv, "second.csv")
        self.assertEqual(frame.known_columns, frozenset({"x", "y"}))
        self.assertEqual(frame.defining_line, 3)

    def test_missing_csv_marks_columns_unknown(self):
        with tempfile.TemporaryDirectory() as temporary:
            program = parse_source(
                "import pandas as pd\nframe = pd.read_csv('missing.csv')\n",
                base_dir=temporary,
            )

        self.assertTrue(program.supported)
        self.assertIsNone(program.symbols.dataframes["frame"].known_columns)

    def test_syntax_error_is_reported(self):
        with self.assertRaises(SyntaxError):
            parse_source("import pandas as pd\nif True\n    pass\n")

    def test_unsupported_loop_reports_reason_and_line(self):
        program = parse_source(
            "import pandas as pd\n"
            "frame = pd.read_csv('missing.csv')\n"
            "for value in frame.columns:\n"
            "    print(value)\n",
            base_dir=Path.cwd(),
        )
        self.assertFalse(program.supported)
        self.assertIn("For", program.unsupported_reason or "")
        self.assertEqual(program.unsupported_line, 3)

    def test_unknown_column_schema_is_represented_by_none(self):
        symbol = DataFrameSymbol(
            variable="frame",
            source_csv="missing.csv",
            known_columns=None,
            defining_line=1,
        )
        self.assertIsNone(symbol.known_columns)

    def test_merge_same_name_left_and_right_keys_keep_one_unsuffixed_column(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "left.csv").write_text(
                "key,shared,left_only\n1,a,10\n",
                encoding="utf-8",
            )
            (root / "right.csv").write_text(
                "key,shared,right_only\n1,b,20\n",
                encoding="utf-8",
            )
            source = (
                "import pandas as pd\n"
                "left = pd.read_csv('left.csv')\n"
                "right = pd.read_csv('right.csv')\n"
                "joined = left.merge(right, left_on='key', right_on='key')\n"
            )
            program = parse_source(source, base_dir=root)

        self.assertTrue(program.supported)
        self.assertEqual(
            program.symbols.dataframes["joined"].known_columns,
            frozenset({"key", "shared_x", "shared_y", "left_only", "right_only"}),
        )

    def test_csv_resolution_uses_one_base_and_passes_it_through_nested_operations(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary) / "base"
            base.mkdir()
            (base.parent / "left.csv").write_text(
                "outer_only\n1\n",
                encoding="utf-8",
            )
            (base.parent / "outer_only.csv").write_text(
                "should_not_be_found\n1\n",
                encoding="utf-8",
            )
            (base / "left.csv").write_text(
                "key,value\n1,10\n",
                encoding="utf-8",
            )
            (base / "right.csv").write_text(
                "key,label\n1,one\n",
                encoding="utf-8",
            )
            source = (
                "import pandas as pd\n"
                "right = pd.read_csv('right.csv')\n"
                "fallback = pd.read_csv('outer_only.csv')\n"
                "sorted_frame = pd.read_csv('left.csv').sort_values('value')\n"
                "joined = pd.read_csv('left.csv').merge(right, on='key')\n"
                "summary = pd.read_csv('left.csv').groupby("
                "'key', as_index=False).agg(total=('value', 'sum'))\n"
            )
            program = parse_source(source, base_dir=base)

        self.assertTrue(program.supported)
        self.assertIsNone(
            program.symbols.dataframes["fallback"].known_columns
        )
        self.assertEqual(
            program.symbols.dataframes["sorted_frame"].known_columns,
            frozenset({"key", "value"}),
        )
        self.assertEqual(
            program.symbols.dataframes["joined"].known_columns,
            frozenset({"key", "value", "label"}),
        )
        self.assertEqual(
            program.symbols.dataframes["summary"].known_columns,
            frozenset({"key", "total"}),
        )

    def test_default_csv_base_is_the_current_working_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("current_dir\n1\n", encoding="utf-8")
            previous_directory = Path.cwd()
            try:
                os.chdir(root)
                program = parse_source(
                    "import pandas as pd\nframe = pd.read_csv('data.csv')\n"
                )
            finally:
                os.chdir(previous_directory)

        self.assertEqual(
            program.symbols.dataframes["frame"].known_columns,
            frozenset({"current_dir"}),
        )

    def test_filters_accept_bitwise_boolean_operators_and_reject_python_boolean_forms(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            accepted = (
                "import pandas as pd\n"
                "df = pd.read_csv('data.csv')\n"
                "both = df[(df['a'] > 0) & (df['b'] < 10)]\n"
                "either = df[(df['a'] > 0) | (df['b'] < 10)]\n"
                "inverted = df[~(df['a'] > 0)]\n"
            )
            accepted_program = parse_source(accepted, base_dir=root)

            rejected_conditions = (
                "(df['a'] > 0) and (df['b'] < 10)",
                "(df['a'] > 0) or (df['b'] < 10)",
                "not (df['a'] > 0)",
                "df['a'] in df['b']",
                "df['a'] not in df['b']",
                "0 < df['a'] < 10",
            )
            rejected_programs = [
                parse_source(
                    "import pandas as pd\n"
                    "df = pd.read_csv('data.csv')\n"
                    f"result = df[{condition}]\n",
                    base_dir=root,
                )
                for condition in rejected_conditions
            ]

        self.assertTrue(accepted_program.supported)
        for condition, program in zip(rejected_conditions, rejected_programs):
            with self.subTest(condition=condition):
                self.assertFalse(program.supported)
                self.assertIsNotNone(program.unsupported_reason)
                self.assertIsNotNone(program.unsupported_line)

    def test_column_selection_requires_a_list(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
            program = parse_source(
                "import pandas as pd\n"
                "df = pd.read_csv('data.csv')\n"
                "result = df['a', 'b']\n",
                base_dir=root,
            )

        self.assertFalse(program.supported)
        self.assertIn("selection", program.unsupported_reason or "")
        self.assertEqual(program.unsupported_line, 3)


if __name__ == "__main__":
    unittest.main()
