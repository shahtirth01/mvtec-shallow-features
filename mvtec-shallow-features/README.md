# mvtec-shallow-features

Layer-wise analysis of shallow vs deep features in memory-bank / distribution-based anomaly detectors (PatchCore, PaDiM) on MVTec AD, built on [anomalib](https://github.com/openvinotoolkit/anomalib).

Course project for DSE312 Computer Vision, IISER Bhopal. Status: **work in progress**.

## Research question

Which backbone depth helps which defect type? Do shallow layers (layer1) improve detection of small defects, and is the effect larger than seed-to-seed noise?

## Fixed setup

- anomalib **1.2.0** (pinned; do not upgrade mid-experiment)
- Backbone: `wide_resnet50_2`, frozen, no fine-tuning (PaDiM is run with this backbone too, so both models share it)
- Train on normal images only
- One experiment = one config in `configs/` + one row per (model, category, seed, layers, tag) in `results/`

## Metrics

Image AUROC, pixel AUROC, PRO, image F1, pixel F1, Accuracy.
AUROC and PRO are threshold-free and are the main metrics. F1/Accuracy depend on a threshold that anomalib fits on the test split, so they are optimistic and reported as secondary.

## Layout

```
configs/    one YAML per experiment
src/        runner and evaluation code
notebooks/  Kaggle notebooks (thin wrappers around src/)
results/    small CSVs only
reports/    report and paper drafts
docs/       decisions.md (decisions + authorship), workflow.md (git rules)
```

## Reproducing a run

1. Open the Kaggle notebook in `notebooks/`.
2. Add the repo token in Kaggle Secrets (see `docs/workflow.md`).
3. Run with the config named in the result row's `tag`.

Datasets and checkpoints are never committed (a PaDiM WRN-50 checkpoint is ~5 GB; Kaggle's disk cap is 19.5 GB).

## Team

Tirth Amit Shah, Rudranshi Patel, Aryan Sanjot Jangir. Author order and responsibilities: `docs/decisions.md`.
