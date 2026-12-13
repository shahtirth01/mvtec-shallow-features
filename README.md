# mvtec-shallow-features

Layer-wise analysis of shallow vs deep features in memory-bank / distribution-based anomaly detectors (PatchCore, PaDiM) on MVTec AD, built on [anomalib](https://github.com/openvinotoolkit/anomalib).

Course project for DSE312 Computer Vision, IISER Bhopal. Status: **experiments stopped (Dec 2026); short technical report drafted**.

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

Full notes, caveats and negative results: [docs/findings.md](docs/findings.md).
Report: [reports/tech_report.pdf](reports/tech_report.pdf).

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
docs/       findings.md, decisions.md (decisions + authorship), workflow.md (git rules)
```

## Reproducing

### 1. Numbers, tables and report (no GPU, from the committed CSVs)

```bash
python analysis/summarize_results.py     # means and per-category deltas, standard library only
python reports/make_tables.py            # rewrites reports/tables/ and prints the numbers quoted in the text
cd reports && latexmk -pdf tech_report.tex
```

### 2. Experiments (Kaggle, T4)

Attach the MVTec AD dataset `ipythonx/mvtec-ad` (the path is `ROOT` in `src/runner.py`). Then:

```python
%cd /kaggle/working
!git clone https://github.com/shahtirth01/mvtec-shallow-features.git
%cd mvtec-shallow-features
!pip install -q -r requirements.txt
import os; os.environ["TQDM_DISABLE"] = "1"
from src import runner
```

`src/compat.py` applies the `imgaug` stub and the matplotlib shim automatically.
Each line below is one run of the study. Run one per session; `sweep` resumes from its `out` file.

```python
W = "/kaggle/working/"
runner.sweep("padim_wrn50_l123",         seeds=(42,), out=W+"padim_wrn50_l123_seed42_v2.csv")   # ~2 h
runner.sweep("patchcore_wrn50_l23",      seeds=(42,), out=W+"patchcore_wrn50_l23_seed42.csv")   # ~1.6 h; also seeds 0, 1
runner.sweep("patchcore_wrn50_l12_ebs3", seeds=(42,), out=W+"patchcore_wrn50_l12_seed42.csv")   # ~9 h; also seed 0
```

The layers 1+2 run is longer than is practical in one session: pass `cats=[...]` and split it into chunks.
Copy the CSVs into `results/` and rebuild as in step 1.

The committed layers 1+2 rows used eval batch sizes 2 to 4 (column `eval_bs`), so their `tag` differs
from a rerun with `_ebs3`. Where each row's code lives is listed in [docs/findings.md](docs/findings.md#provenance).

### 3. Map analyses (defect types, AUPRO check, figure, warning pilot)

Run both configs with `maps=True` on cable, tile, toothbrush, transistor and wood, seed 42
(about 30 MB per file, in `/kaggle/working/maps`), then with numpy, scipy and matplotlib:

```bash
python analysis/analyze_maps.py --maps <folder> --out <dir>
python analysis/make_figure.py  --maps <folder>
python analysis/warn_pilot.py   --maps <folder> --out <dir>
```

Datasets, checkpoints and maps are never committed.

## Team

Tirth Amit Shah (author), Rudranshi Patel and Aryan Sanjot Jangir (co-authors).

## License

Code: [MIT](LICENSE). The MVTec AD images shown in `reports/` (the figure and the report PDF) are not
covered by it: the dataset is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) by MVTec (non-commercial use).
