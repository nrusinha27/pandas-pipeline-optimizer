"""Small tests that verify the project scaffold."""

import unittest
import ast
from pathlib import Path

from optimizer.frontend import DataFrameSymbol, SymbolTable
from optimizer.ir import IROperation, IRProgram, OperationKind


class ScaffoldTests(unittest.TestCase):
    def test_supported_operation_names_exist(self):
        self.assertEqual(OperationKind.READ_CSV.value, "read_csv")
        self.assertEqual(OperationKind.PRINT.value, "print")

    def test_ir_program_accepts_operations(self):
        program = IRProgram()
        node = ast.parse("df = pd.read_csv('data.csv')").body[0]
        program.append(
            IROperation(
                kind=OperationKind.READ_CSV,
                result="df",
                lineno=node.lineno,
                node=node,
            )
        )
        self.assertEqual(program.operations[0].result, "df")
        self.assertEqual(program.operations[0].lineno, 1)
        self.assertIs(program.operations[0].node, node)

    def test_filter_tracks_condition_columns(self):
        operation = IROperation(
            kind=OperationKind.FILTER,
            condition_columns=frozenset({"sales", "region"}),
        )
        self.assertEqual(operation.condition_columns, frozenset({"sales", "region"}))

    def test_symbol_table_tracks_dataframe_metadata(self):
        symbol = DataFrameSymbol(
            variable="sales",
            source_csv="data/sales.csv",
            known_columns=frozenset({"name", "sales", "region"}),
            defining_line=3,
        )
        symbols = SymbolTable(dataframes={"sales": symbol})
        self.assertEqual(symbols.dataframes["sales"].source_csv, "data/sales.csv")
        self.assertEqual(symbols.dataframes["sales"].defining_line, 3)

    def test_symbol_table_allows_unknown_columns(self):
        symbol = DataFrameSymbol(
            variable="result",
            source_csv=None,
            known_columns=None,
            defining_line=7,
        )
        self.assertIsNone(symbol.known_columns)

    def test_examples_have_matching_pairs(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        inputs = sorted(examples.glob("*.in.py"))
        expected = sorted(examples.glob("*.out.py"))
        self.assertEqual(len(inputs), 7)
        self.assertEqual(len(expected), 7)


if __name__ == "__main__":
    unittest.main()
