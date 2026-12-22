# Pandas Pipeline Optimizer

This course project reads a supported Python/pandas script and safely rewrites
it to remove unneeded work. It uses Python's `ast` module for parsing and
source generation.

## Pipeline

`source -> AST and DataFrame symbol table -> IR -> column liveness analysis -> rewrite -> new source`

## Supported input

The implementation accepts straight-line scripts using:

- `pandas.read_csv`
- boolean filters
- column selection
- `merge`
- `groupby` aggregation
- `sort_values`
- `to_csv`
- `print`

## Safety

The optimizer returns the original source unchanged if it sees unsupported
syntax or cannot prove a rewrite safe. It prunes unused CSV columns when the
analysis says pruning is safe. It can also move a filter before a column
selection, or before a stable `sort_values` that preserves the index, when the
intermediate DataFrame has no other uses and the filter columns exist at the
new position. It removes unused `read_csv` results when the CSV schema is
available, and unused literal column selections only when their input schema
proves the selected columns exist. Filters are never moved across merges or
groupby aggregations.
If a whole DataFrame is sent to `print` or `to_csv`, every column is considered
used.

## Project layout

- `optimizer/frontend.py`: parses source and creates the AST plus a DataFrame-only
  symbol table. Each symbol records its source CSV, known columns, and defining
  line; `known_columns` is `None` when columns are unknown.
- `optimizer/ir.py`: defines supported operations and builds the pipeline IR.
  Operations retain their line number and original AST node, and filters retain
  the columns read by their condition.
- `optimizer/analysis.py`: computes which columns are live at each step.
- `optimizer/rewrite.py`: applies safe filter pushdown, dead-code removal, and
  CSV column pruning.
- `optimizer/graph.py`: creates a DOT data-flow graph with liveness labels.
- `optimizer/warnings_check.py`: reports slow `.iterrows()` usage without
  rewriting the source.
- `optimizer/cli.py`: runs the pipeline from a file or command line.
- `tests/`: frontend, IR, analysis, rewrite, and example comparison tests.
- `examples/`: input scripts and expected output scripts.
- `data/`: small CSV inputs used by examples.

## Run

```powershell
python -m optimizer.cli input.py -o output.py
```

Install dependencies with:

```powershell
pip install -r requirements.txt
```
