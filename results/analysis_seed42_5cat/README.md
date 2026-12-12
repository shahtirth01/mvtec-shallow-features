# analysis_seed42_5cat

Outputs of `analysis/analyze_maps.py` on raw anomaly maps (`src/runner.py`, `maps=True`).
Seed 42, PatchCore wide_resnet50_2, coreset 0.1, k=9, resize256_crop224; configs l23 (layers 2+3)
and l12 (layers 1+2); categories cable, tile, toothbrush, transistor, wood. Run date 2026-12-11.

| File | Content |
|---|---|
| `aupro_validation.csv` | independent common-threshold PRO (raw and min-max-normalised+clamped maps) per config x category, saturation fractions, normalisation constants. `csv` column is empty (no `--csvs` given); compare with the logged `pixel_AUPRO` in the experiment-branch CSVs. |
| `aupro_delta_by_implementation.csv` | l12 minus l23 AUPRO per category under each implementation. The MEAN row covers these 5 categories only and is NOT the 15-category headline (+0.0195). |
| `per_defect_type.csv` | per defect type (vs good images): image AUROC, pixel AUROC, AUPRO for l23 and l12, l12 minus l23 with 95% bootstrap intervals (images resampled, paired across configs). |
| `size_vs_gain.csv` | Spearman correlation between the per-image score shift (l12 minus l23, z-scored within category) and log defect area. |

Reproduce: `python analysis/analyze_maps.py --maps <folder of .npz> --out <dir>`
(the .npz maps are about 30 MB each and are not committed).

Caveats: one seed, 5 of 15 categories, 10-30 defective images per type, evaluation at the 224 crop only.
Bootstrap intervals do not include training-run variance. The structural-vs-local grouping of defect
types was made after seeing the numbers: exploratory, not confirmatory.
