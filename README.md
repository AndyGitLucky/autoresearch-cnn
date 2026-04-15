# autoresearch-cnn

Autonomous experiment setup for improving the CNN from `emotion-detection-cnn` without modifying the original reference projects.

The project keeps the workflow ideas from `autoresearch`:

- one stable data/evaluation path
- one main experiment entry point: `train.py`
- machine-readable run output
- `results.tsv` for keep/discard logging

Unlike `autoresearch`, this project stays on TensorFlow/Keras and targets facial emotion classification.

## Goals

- improve the existing emotion-classification baseline
- keep the original export format compatible with the current Keras model export
- keep the codebase small so an agent can iterate safely

## Project layout

```text
prepare.py          dataset/setup validation
train.py            baseline model + training entry point
program.md          autonomous experiment instructions
results.tsv         experiment log
src/config.py       fixed paths and constants
src/data.py         dataset loading and optional Kaggle download
src/evaluator.py    fixed evaluation metrics
src/export.py       compatible model export helpers
src/runtime.py      TensorFlow runtime helpers
```

## Usage

Prepare the dataset:

```bash
uv run prepare.py
```

Run a baseline training:

```bash
uv run train.py
```

Export a trained model with versioning:

```bash
uv run train.py --export-tag improved-v1
```

## Primary metric

The official comparison metric is `weighted_f1`.

Higher is better.
