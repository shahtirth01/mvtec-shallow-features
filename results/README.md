# results/

One CSV per run, one row per category. `pixel_AUPRO` is the headline localization metric;
`pixel_PRO` (fixed threshold) is for reference only.

| Files | Content |
|---|---|
| `patchcore_wrn50_l23_seed{0,1,42}.csv` | PatchCore, layers 2+3 |
| `patchcore_wrn50_l12_seed{0,42}.csv` | PatchCore, layers 1+2 (eval batch size in `eval_bs`) |
| `padim_wrn50_l123_seed42_v2.csv` | PaDiM, layers 1+2+3 |
| `padim_wrn50_l123_seed42_baseline.csv` | older PaDiM run, superseded by `_v2` |
| `analysis_seed42_5cat/` | AUPRO validation and defect-type analysis |
| `warn_pilot/` | warning pilot (negative result) |

F1 and Accuracy use a threshold fitted on the test split, so they are optimistic.
