# results/

Small CSVs only. One row per (model, category, seed, layers, tag).

Columns: model, category, seed, layers, tag, image_auroc, pixel_auroc, pro, image_f1, pixel_f1, accuracy

Notes:
- Accuracy is not logged yet (the prof's brief asks for it).
- F1/Accuracy use a threshold fit on the test split, so they are optimistic. AUROC and PRO are threshold-free.
- Single-seed results are descriptive only, not evidence of an effect.
