# Prediction Project

## Purpose

A teaching project demonstrating the end-to-end ML engineering workflow in Python — from data exploration through model training to inference. The focus is on understanding the **process and artefacts** of ML engineering, not the mathematics.

## Tech Stack

- Python 3.12+
- Type hints everywhere (strict typing)
- scikit-learn for modelling
- pandas for data manipulation
- matplotlib/seaborn for visualisation
- joblib for model serialisation
- pytest for testing

## Project Structure

```
prediction-project/
├── data/               # Raw and processed datasets
├── notebooks/          # Jupyter notebooks for exploration (numbered steps)
├── src/                # Production-quality typed Python modules
│   ├── data/           # Data loading and preprocessing
│   ├── features/       # Feature engineering
│   ├── model/          # Model training and evaluation
│   └── inference/      # Prediction/inference pipeline
├── models/             # Serialised trained model artefacts (.joblib)
├── tests/              # Mirrors src/ structure
└── pyproject.toml      # Project config and dependencies
```

## Conventions

- Follow Clean Code principles — small focused functions, meaningful names, minimal side effects.
- Constructor injection for all dependencies.
- TDD: write a failing test first, then production code to pass it. Commit after each green test.
- Test classes mirror the class under test, suffixed with `Test`.
- Test methods are human-readable descriptions (e.g. `test_ensures_it_normalises_features`).
- Never include `Co-Authored-By` in commit messages.
- Run the full test suite before every commit.
- Type hints on all function signatures and class attributes.
- Docstrings only where the intent isn't obvious from the name/types.

## Learning Log

Maintain `learning-log.md` in the project root. Add a brief entry every time a meaningful step is completed. Keep entries concise — what was done and the key takeaway.

## Notebook Demonstrations

For every step in the workflow, add a corresponding section to the Jupyter notebook (`notebooks/01_explore_data.ipynb`) that demonstrates the production code in action with real data and visual output.

## Dataset

California Housing (built into scikit-learn) — predicting median house value from census features.

## Workflow Steps

1. **Explore** — Load data, visualise distributions and correlations (notebook)
2. **Prepare** — Clean, split, and preprocess data (src/data)
3. **Engineer features** — Transform and select features (src/features)
4. **Train** — Fit model, tune hyperparameters (src/model)
5. **Evaluate** — Metrics, residual plots, validation (src/model)
6. **Serialise** — Save trained model artefact (models/)
7. **Infer** — Load model and predict on new data (src/inference)
