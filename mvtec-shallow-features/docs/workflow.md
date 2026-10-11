# Workflow

## Branches and PRs

- `main` is protected by convention: nobody pushes to it directly.
- One branch per experiment or task: `exp/patchcore-l12`, `feat/pro-metric`, `docs/novelty-table`.
- Open a PR into `main`; a teammate (not the author) reviews and merges.

## Commits

Format: `type(scope): what`, e.g. `feat(runner): log accuracy per run`, `exp(patchcore): layers 1+2 seed 42`, `docs(decisions): add authorship table`.
Types: feat, fix, exp, docs, chore.

One experiment = one config in `configs/` + one short commit + its results CSV in `results/`.

## Never commit

Datasets, checkpoints, anomaly-map images, tokens. `.gitignore` covers these; check `git status` before every commit.

## Using the repo from Kaggle

Private repo, so Kaggle needs a token:
1. Create a fine-grained personal access token on GitHub (read-only, this repo only, Contents: read).
2. In the Kaggle notebook: Add-ons → Secrets → add secret `GITHUB_TOKEN`, attach it to the notebook.
3. In a cell:
   ```python
   from kaggle_secrets import UserSecretsClient
   token = UserSecretsClient().get_secret("GITHUB_TOKEN")
   !git clone https://{token}@github.com/<owner>/mvtec-shallow-features.git
   ```
4. Never print the token or leave it in a saved cell output. Each teammate adds their own secret.
5. To save results, download the CSV from Kaggle and commit it from your own machine (read-only tokens cannot push).
