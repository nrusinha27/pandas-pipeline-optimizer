"""Tests for slow-pattern warning checks."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from optimizer.cli import main
from optimizer.frontend import parse_source
from optimizer.warnings_check import check_slow_patterns


class SlowPatternWarningTests(unittest.TestCase):
    def test_warns_about_iterrows_inside_an_unsupported_loop(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "for index, row in df.iterrows():\n"
            "    print(row)\n"
        )
        self.assertFalse(parse_source(source).supported)

        warnings = check_slow_patterns(source)

        self.assertEqual(len(warnings), 1)
        self.assertEqual(warnings[0].lineno, 3)
        self.assertEqual(warnings[0].pattern, ".iterrows()")
        self.assertIn("can be slow", warnings[0].message)
        self.assertIn(".itertuples()", warnings[0].suggestion)

    def test_returns_no_warning_for_script_without_iterrows(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "print(df)\n"
        )
        self.assertEqual(check_slow_patterns(source), [])

    def test_cli_prints_warnings_for_unsupported_script_without_rewriting(self):
        source = (
            "import pandas as pd\n"
            "df = pd.read_csv('data.csv')\n"
            "for index, row in df.iterrows():\n"
            "    print(row)\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "input.py"
            output_path = root / "output.py"
            input_path.write_text(source, encoding="utf-8")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result_code = main([str(input_path), "-o", str(output_path)])

            self.assertEqual(output_path.read_text(encoding="utf-8"), source)

        self.assertEqual(result_code, 0)
        self.assertIn("Slow-pattern warnings:", output.getvalue())
        self.assertIn("line 3", output.getvalue())
        self.assertIn("Suggestion:", output.getvalue())


if __name__ == "__main__":
    unittest.main()
