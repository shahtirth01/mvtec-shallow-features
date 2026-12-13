# Workflow

## Branches and PRs

- `main` is protected by convention: nobody pushes to it directly.
- One branch per experiment or task: `exp/patchcore-l12`, `feat/pro-metric`, `docs/novelty-table`.
- Open a PR into `main`; a teammate (not the author) reviews and merges.

## Commits

Format: `type(scope): what`, e.g. `feat(runner): log accuracy per run`, `exp(patchcore): layers 1+2 seed 42`, `docs(decisions): add authorship table`.
Types: feat, fix, exp, docs, chore.

One experiment = one config in `CONFIGS` (`src/runner.py`) + one short commit + its results CSV in `results/`.

## Never commit

Datasets, checkpoints, anomaly-map images, tokens. `.gitignore` covers these; check `git status` before every commit.

## Kaggle

The repo is public, so no token is needed to clone it (setup cells are in the main README).
Kaggle does not commit: download the CSVs and commit them from your own machine.
