"""Tests for IR data-flow graphs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from optimizer.analysis import analyze_columns
from optimizer.frontend import parse_source
from optimizer.graph import build_data_flow_dot
from optimizer.ir import build_ir


class DataFlowGraphTests(unittest.TestCase):
    def _build_graph(self, source: str, base_dir: Path) -> str:
        parsed = parse_source(source, base_dir=base_dir)
        program = build_ir(parsed)
        analysis = analyze_columns(program)
        return build_data_flow_dot(program, analysis)

    def test_reassignment_creates_distinct_definition_nodes_and_edges(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("first,spare\n1,2\n", encoding="utf-8")
            source = (
                "import pandas as pd\n"
                "df = pd.read_csv('data.csv')\n"
                "df = df[['first']]\n"
                "print(df)\n"
            )
            dot = self._build_graph(source, root)

        self.assertIn("result: df@1", dot)
        self.assertIn("result: df@2", dot)
        self.assertIn("op_0 -> op_1 [label=\"needed: first\"]", dot)
        self.assertIn("op_1 -> op_2", dot)
        self.assertIn("Line 2", dot)
        self.assertIn("Line 3", dot)

    def test_merge_has_edges_from_both_inputs_with_needed_columns(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "left.csv").write_text(
                "id,shared,left_only\n1,A,10\n",
                encoding="utf-8",
            )
            (root / "right.csv").write_text(
                "id,shared,right_only\n1,X,100\n",
                encoding="utf-8",
            )
            source = (
                "import pandas as pd\n"
                "left = pd.read_csv('left.csv')\n"
                "right = pd.read_csv('right.csv')\n"
                "joined = left.merge(right, on='id')\n"
                "print(joined[['shared_x']])\n"
            )
            dot = self._build_graph(source, root)

        self.assertIn("op_0 -> op_2", dot)
        self.assertIn("op_1 -> op_2", dot)
        self.assertEqual(dot.count("needed: id, shared"), 2)

    def test_unused_results_are_marked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.csv").write_text("first\n1\n", encoding="utf-8")
            dot = self._build_graph(
                "import pandas as pd\ndead = pd.read_csv('data.csv')\n",
                root,
            )

        self.assertIn("result: dead@1", dot)
        self.assertIn("UNUSED RESULT", dot)

    def test_unsupported_program_has_an_explanatory_graph_node(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "for index, row in df.iterrows():\n"
            "    print(row)\n"
        )
        parsed = parse_source(source)
        program = build_ir(parsed)
        analysis = analyze_columns(program)
        dot = build_data_flow_dot(program, analysis)

        self.assertIn("Unsupported at line 3", dot)
        self.assertIn("digraph pandas_pipeline", dot)


if __name__ == "__main__":
    unittest.main()
