# mvtec-shallow-features

Layer-wise analysis of shallow vs deep features in memory-bank / distribution-based anomaly detectors (PatchCore, PaDiM) on MVTec AD, built on [anomalib](https://github.com/openvinotoolkit/anomalib).

Course project for DSE312 Computer Vision, IISER Bhopal. Status: **experiments stopped (Dec 2026); short technical report in progress**.

## Question

How does PatchCore change on MVTec AD when it uses layers 1+2 instead of layers 2+3?

## Main result

Means over 15 categories, anomalib 1.2.0, 224 crop (PatchCore) / 256 resize (PaDiM):

| Config | Seeds | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---|---|---|
| PaDiM, layers 1+2+3 | 1 | 0.954 | 0.973 | 0.928 |
| PatchCore, layers 2+3 | 3 | 0.988 | 0.977 | 0.911 |
| PatchCore, layers 1+2 | 2 | 0.981 | 0.975 | 0.931 |

- Layers 1+2 raise AUPRO by 0.0195 (13 of 15 categories) and lower image AUROC by 0.007.
- Transistor is the clear failure (AUPRO -0.137). Cable loses 0.074 image AUROC.
- Exploratory, one seed, 5 categories: the losses sit in `cut_lead`, `misplaced` and `cable_swap`
  ([per defect type](results/analysis_seed42_5cat/per_defect_type.csv)).
- The absolute AUPRO differs from the published PatchCore numbers for reasons not yet explained,
  so compare only within this repository.
- This is not a new method. Earlier layers helping localization is already reported in prior work.

![Localization: one gain and one failure](reports/fig_success_failure.png)

Top: layers 1+2 give a tighter response along a wood scratch. Bottom: on a cut transistor lead they
respond mainly at the cut ends, while layers 2+3 cover more of the missing region. Each row shows the
median image of its defect type by per-image pixel AUROC difference; the two types were picked after
seeing the results. Heatmaps are scaled with each run's own anomalib normalisation, so compare the
spatial pattern, not brightness, between columns.

Rebuild the tables: `python analysis/summarize_results.py`

## Fixed setup

- anomalib **1.2.0** (pinned; do not upgrade mid-experiment)
- Backbone: `wide_resnet50_2`, frozen, no fine-tuning (PaDiM is run with this backbone too, so both models share it)
- Train on normal images only
- One experiment = one config in `CONFIGS` (`src/runner.py`) + one row per category in a results CSV

## Metrics

Image AUROC, pixel AUROC, AUPRO (FPR <= 0.3), image F1, pixel F1, Accuracy.
AUROC and AUPRO are threshold-free and are the main metrics. F1/Accuracy depend on a threshold that anomalib fits on the test split, so they are optimistic and reported as secondary.

## Layout

```
src/        runner (configs live in runner.py)
analysis/   table rebuild, anomaly-map analysis, figure, warning pilot
results/    small CSVs only
reports/    report and figures
docs/       decisions.md (decisions + authorship), workflow.md (git rules)
```

## Reproducing

On a Kaggle T4 with MVTec AD attached and `anomalib==1.2.0` installed, from the repo root:

```python
from src import runner
runner.sweep("patchcore_wrn50_l23", seeds=(42,), out="/kaggle/working/l23.csv")
runner.sweep("patchcore_wrn50_l12_ebs3", seeds=(42,), out="/kaggle/working/l12.csv")
```

Add `maps=True` to save the raw anomaly maps (about 30 MB per category), then run
`python analysis/analyze_maps.py --maps <folder> --out <dir>`.

Datasets, checkpoints and maps are never committed.

## Team

Tirth Amit Shah, Rudranshi Patel, Aryan Sanjot Jangir. Author order and responsibilities: `docs/decisions.md`.
