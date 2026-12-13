# Findings and notes

Everything here comes from the CSVs in `results/` unless it says otherwise. Numbers are for
anomalib 1.2.0, WideResNet-50, 224 crop. l23 = PatchCore layers 2+3, l12 = layers 1+2.

## Results

- AUPRO l23 0.9112 (3 seeds), l12 0.9307 (2 seeds): +0.0195, median +0.029, 13/15 categories up,
  all 5 textures up. Without transistor the mean gain is 0.031.
- Pixel F1 +0.038, pixel AUROC -0.0015, image AUROC -0.007, image F1 -0.010, accuracy -0.011.
- Failures: transistor (AUPRO -0.137, image AUROC -0.046), cable (image AUROC -0.074).
- Seed spread: AUPRO SD 0.0002 across l23 seed means; worst single-category range 0.0058 (grid).
  Seeds only change coreset initialisation, so this is not a measure of generalisation.
- PaDiM: the older run (`_baseline.csv`) and the rerun (`_v2.csv`) agree within 0.0005 on the
  metrics both logged.

## Defect types (exploratory: seed 42, 5 categories)

- Largest AUPRO losses: transistor `cut_lead` -0.316, `misplaced` -0.214, `cable_swap` -0.182.
- Gains: toothbrush +0.063, wood `scratch` +0.059, wood `hole` +0.032, tile `crack` +0.028.
- Size vs score shift: pooled Spearman rho -0.22, but size and defect kind are confounded in cable
  and transistor.
- "Arrangement defects need layer 3" is a reading made after seeing the numbers. Not tested.

## Metric check

- An independent PRO on raw maps matches anomalib's logged AUPRO within 0.0003 (5 categories x
  2 configs). Clamping changes AUPRO by less than 1e-6.
- Not done: MVTec's official script, evaluation at original resolution.

## Open problem: absolute AUPRO differs from published PatchCore

Published values as noted from the PatchCore paper (arXiv 2106.08265, Table S3, PatchCore-10):
mean PRO 93.5 vs our l23 91.1. Transistor 83.5 published vs 94.5 ours, tile 87.4 vs 79.1,
toothbrush 91.4 vs 85.7, wood 89.6 vs 84.9. AUROCs are within about 0.3 points. Cause unknown
(resolution/crop and implementation are untested). **Do not compare absolute AUPRO to published numbers.**

## Warning pilot (negative)

Disagreement between l12 and l23 heatmaps did not flag l12 misses better than a low image score
(12 vs 14 of 16, transistor excluded). Stopped by its pre-written rule; do not retune.
See `results/warn_pilot/`.

## Prior work: what not to claim

- Earlier layers helping localization is already reported (Heckler et al., CVPR Workshops 2023).
- The PatchCore paper already shows lower image AUROC for levels 1+2 than 2+3. In its ablation
  1+2 roughly ties 2+3 on PRO, and adding level 1 to 2+3 does not hurt transistor. The values read
  from its figures are approximate.
- Heckler and Konig (VISAPP 2024) select a layer per category, so any layer-fusion claim would need
  to beat per-category selection.

## Confounds and caveats

- PaDiM resizes to 256 with no crop; PatchCore crops to 224. PaDiM vs PatchCore is not controlled.
  l12 vs l23 share the transform.
- F1 and accuracy use thresholds fitted on the test split.
- l12 runs mix eval batch sizes 2, 3 and 4. A toothbrush check at 3 vs 4 gave identical metrics
  (noted during the work; that CSV is not committed).
- Not run: l123, more l12 seeds, a second dataset, latency or memory measurement.

## Kaggle and memory notes

- l12 has 3136 patches per image (784 for l23); at eval batch 32 the distance matrix does not fit a
  T4. Use `patchcore_wrn50_l12_ebs3` (tile fails at 4). Plain `patchcore_wrn50_l12` runs out of memory.
- `/kaggle/working` is wiped when a session stops; keep each session to one config or chunk.
- "skip (done)" means the CSV row exists, not that the map file does.
- A category with no CSV row after its run failed: search the log for "FAILED".
- A downloaded `.npz` may be named `.zip`; rename it, do not extract it.

## Provenance

The `git` column of each CSV names the code that produced the row.

| Hash | Produced | Kept by |
|---|---|---|
| `83de37d` | PaDiM `_v2`, l23 seed 42 | history of `main` |
| `1fad62f` | l23 seeds 0 and 1, l12 seed 0, part of l12 seed 42 | history of `main` |
| `bd1a4a0` | l12 seed 42 rows with `eval_bs` 2 | history of `main` (ours-merge, no file changes) |
| `21a61ef` | first notebook, source of the older PaDiM run (inferred from its CSV format) | history of `main` (ours-merge, no file changes) |
