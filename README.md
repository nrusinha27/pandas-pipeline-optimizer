# Pandas Pipeline Optimizer

This course project reads a Python/pandas script and rewrites it to remove
unneeded work. It uses Python's `ast` module and is currently a project
skeleton; optimizer behavior is intentionally not implemented yet.

## Pipeline

`source -> AST and DataFrame symbol table -> IR -> column liveness analysis -> rewrite -> new source`

## Supported input

The planned implementation accepts straight-line scripts using:

- `pandas.read_csv`
- boolean filters
- column selection
- `merge`
- `groupby` aggregation
- `sort_values`
- `to_csv`
- `print`

## Safety

If the optimizer sees any unsupported statement or cannot prove what is safe,
it returns the original source unchanged. If a whole DataFrame is sent to
`print`, `to_csv`, or otherwise used as a whole, every one of its columns is
considered used.

## Project layout

- `optimizer/frontend.py`: parses source and creates the AST plus a DataFrame-only
  symbol table. Each symbol records its source CSV, known columns, and defining
  line; `known_columns` is `None` when columns are unknown.
- `optimizer/ir.py`: defines supported operations and builds the pipeline IR.
  Operations retain their line number and original AST node, and filters retain
  the columns read by their condition.
- `optimizer/analysis.py`: computes which columns are live at each step.
- `optimizer/rewrite.py`: applies safe source rewrites.
- `optimizer/cli.py`: runs the pipeline from a file or command line.
- `tests/`: scaffold tests.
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
