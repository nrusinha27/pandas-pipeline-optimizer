"""Tests for frontend-validated IR construction and reporting."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from optimizer.frontend import parse_source
from optimizer.ir import (
    ColumnRef,
    OperationKind,
    build_ir,
    format_ir_table,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_example(filename: str):
    path = PROJECT_ROOT / "examples" / filename
    return parse_source(path.read_text(encoding="utf-8"), base_dir=PROJECT_ROOT)


class IRTests(unittest.TestCase):
    def test_example_02_records_operations_and_columns_in_source_order(self):
        program = build_ir(parse_example("02_late_filter.in.py"))
        self.assertEqual(
            [operation.kind for operation in program.operations],
            [
                OperationKind.READ_CSV,
                OperationKind.SELECT_COLUMNS,
                OperationKind.FILTER,
                OperationKind.PRINT,
            ],
        )
        read_csv, selection, filter_op, print_op = program.operations
        self.assertEqual(read_csv.result, "sales")
        self.assertEqual(read_csv.columns, frozenset({"name", "region", "sales", "year"}))
        self.assertEqual(selection.result, "selected")
        self.assertEqual(selection.inputs, ("sales",))
        self.assertEqual(selection.read_columns, frozenset({"name", "sales", "region"}))
        self.assertEqual(selection.columns, frozenset({"name", "sales", "region"}))
        self.assertEqual(filter_op.result, "filtered")
        self.assertEqual(filter_op.inputs, ("selected",))
        self.assertEqual(filter_op.read_columns, frozenset({"sales"}))
        self.assertEqual(filter_op.condition_columns, frozenset({"sales"}))
        self.assertEqual(filter_op.columns, selection.columns)
        self.assertEqual(print_op.inputs, ("filtered",))
        self.assertEqual(print_op.read_columns, filter_op.columns)
        self.assertTrue(all(isinstance(operation.node, ast.AST) for operation in program.operations))
        self.assertEqual([operation.lineno for operation in program.operations], [3, 4, 5, 6])

    def test_reassignment_and_chained_expressions_create_ordered_operations(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data/sales.csv').sort_values('sales')\n"
            "df = df[df['sales'] > 1]\n"
        )
        program = build_ir(parse_source(source, base_dir=PROJECT_ROOT))
        operations = program.operations
        self.assertEqual(
            [operation.kind for operation in operations],
            [OperationKind.READ_CSV, OperationKind.SORT_VALUES, OperationKind.FILTER],
        )
        read_csv, sort_op, filter_op = operations
        self.assertTrue(read_csv.result.startswith("_ir_tmp_"))
        self.assertEqual(sort_op.result, "df")
        self.assertEqual(sort_op.inputs, (read_csv.result,))
        self.assertEqual(sort_op.read_columns, frozenset({"sales"}))
        self.assertEqual(filter_op.result, "df")
        self.assertEqual(filter_op.inputs, ("df",))
        self.assertEqual(filter_op.read_columns, frozenset({"sales"}))

    def test_example_03_merge_captures_keys_options_and_input_lineage(self):
        program = build_ir(parse_example("03_merge_unused.in.py"))
        merge = next(
            operation
            for operation in program.operations
            if operation.kind == OperationKind.MERGE
        )
        self.assertEqual(merge.inputs, ("sales", "regions"))
        self.assertEqual(merge.arguments["how"], "inner")
        self.assertEqual(merge.arguments["on"], ("region",))
        self.assertEqual(merge.arguments["suffixes"], ("_x", "_y"))
        self.assertEqual(merge.read_columns, frozenset({"region"}))
        self.assertEqual(
            merge.column_lineage["name"],
            (ColumnRef("sales", "name"),),
        )
        self.assertEqual(
            merge.column_lineage["manager"],
            (ColumnRef("regions", "manager"),),
        )
        self.assertEqual(
            merge.column_lineage["region"],
            (ColumnRef("sales", "region"), ColumnRef("regions", "region")),
        )

    def test_merge_records_distinct_left_right_keys_and_custom_suffixes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "left.csv").write_text("left_key,shared\n1,a\n", encoding="utf-8")
            (root / "right.csv").write_text("right_key,shared\n1,b\n", encoding="utf-8")
            source = (
                "import pandas as pd\n"
                "left = pd.read_csv('left.csv')\n"
                "right = pd.read_csv('right.csv')\n"
                "joined = left.merge(right, left_on='left_key', right_on='right_key', "
                "how='left', suffixes=('_L', '_R'))\n"
            )
            program = build_ir(parse_source(source, base_dir=root))

        merge = program.operations[-1]
        self.assertEqual(merge.kind, OperationKind.MERGE)
        self.assertEqual(merge.arguments["how"], "left")
        self.assertEqual(merge.arguments["left_on"], ("left_key",))
        self.assertEqual(merge.arguments["right_on"], ("right_key",))
        self.assertEqual(merge.arguments["suffixes"], ("_L", "_R"))
        self.assertEqual(
            merge.columns,
            frozenset({"left_key", "right_key", "shared_L", "shared_R"}),
        )
        self.assertEqual(merge.column_lineage["shared_L"], (ColumnRef("left", "shared"),))
        self.assertEqual(merge.column_lineage["shared_R"], (ColumnRef("right", "shared"),))

    def test_example_04_groupby_and_sort_record_their_read_columns(self):
        program = build_ir(parse_example("04_groupby_sort.in.py"))
        groupby, sort, print_op = program.operations[1:]
        self.assertEqual(groupby.kind, OperationKind.GROUPBY_AGGREGATION)
        self.assertEqual(groupby.read_columns, frozenset({"region", "sales"}))
        self.assertEqual(groupby.columns, frozenset({"region", "total"}))
        self.assertEqual(groupby.arguments["aggregations"], {"total": ("sales", "sum")})
        self.assertEqual(groupby.column_lineage["total"], (ColumnRef("sales", "sales"),))
        self.assertEqual(sort.kind, OperationKind.SORT_VALUES)
        self.assertEqual(sort.read_columns, frozenset({"total"}))
        self.assertEqual(print_op.read_columns, frozenset({"region", "total"}))

    def test_print_and_to_csv_of_whole_frames_read_every_column(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data/sales.csv')\n"
            "print(df)\n"
            "df.to_csv('output.csv')\n"
        )
        program = build_ir(parse_source(source, base_dir=PROJECT_ROOT))
        expected = frozenset({"name", "region", "sales", "year"})
        print_op, csv_op = program.operations[1:]
        self.assertEqual(print_op.kind, OperationKind.PRINT)
        self.assertEqual(print_op.read_columns, expected)
        self.assertEqual(csv_op.kind, OperationKind.TO_CSV)
        self.assertEqual(csv_op.read_columns, expected)

    def test_to_csv_with_columns_only_reads_the_requested_columns(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data/sales.csv')\n"
            "df.to_csv('output.csv', columns=['name', 'sales'])\n"
        )
        program = build_ir(parse_source(source, base_dir=PROJECT_ROOT))
        self.assertEqual(program.operations[-1].kind, OperationKind.TO_CSV)
        self.assertEqual(program.operations[-1].read_columns, frozenset({"name", "sales"}))

    def test_unsupported_program_returns_no_operations_and_frontend_reason(self):
        source = (
            "import pandas as pd\n"
            "sales = pd.read_csv('data/sales.csv')\n"
            "for column in sales.columns:\n"
            "    print(column)\n"
        )
        parsed = parse_source(source, base_dir=PROJECT_ROOT)
        program = build_ir(parsed)
        self.assertFalse(program.supported)
        self.assertEqual(program.operations, [])
        self.assertEqual(program.unsupported_reason, parsed.unsupported_reason)
        self.assertEqual(program.unsupported_line, 3)

    def test_missing_csv_columns_remain_unknown_through_whole_frame_print(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = (
                "import pandas as pd\n"
                "df = pd.read_csv('missing.csv')\n"
                "print(df)\n"
            )
            program = build_ir(parse_source(source, base_dir=temporary))
        self.assertIsNone(program.operations[0].columns)
        self.assertIsNone(program.operations[-1].read_columns)

    def test_ir_uses_the_frontend_base_directory_for_csv_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "custom.csv").write_text("first,second\n1,2\n", encoding="utf-8")
            source = "import pandas as pd\ndf = pd.read_csv('custom.csv')\n"
            program = build_ir(parse_source(source, base_dir=root))

        self.assertEqual(program.operations[0].columns, frozenset({"first", "second"}))

    def test_ir_table_is_readable_and_shows_lineage(self):
        table = format_ir_table(build_ir(parse_example("03_merge_unused.in.py")))
        self.assertIn("kind", table)
        self.assertIn("merge", table)
        self.assertIn("region <- sales.region, regions.region", table)


if __name__ == "__main__":
    unittest.main()
