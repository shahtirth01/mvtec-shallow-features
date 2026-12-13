# Warning pilot: can we tell when the layers-1+2 heatmap points at the wrong place?

Run 2026-12-12 with `analysis/warn_pilot.py` (the protocol is in its docstring). **Result: STOP**,
disagreement between the two configs did not beat the low-image-score baseline.

Exploratory: seed 42, five categories already seen in the defect-type analysis, defective images only.
The rule was written before the run; this commit was made after it.

A miss is a hottest point of the l12 map more than 5 px outside the ground-truth mask.
The method columns are misses caught when reviewing 20% of each category's defective images.

| Category | Defective | Reviewed | l12 misses | l23 misses | Random (expected) | Disagreement | Low score | Spread | Second peak |
|---|---|---|---|---|---|---|---|---|---|
| cable | 92 | 19 | 11 | 6 | 2.3 | 9 | 9 | 7 | 4 |
| tile | 84 | 17 | 2 | 2 | 0.4 | 1 | 2 | 2 | 1 |
| toothbrush | 30 | 6 | 1 | 3 | 0.2 | 0 | 1 | 0 | 1 |
| transistor | 40 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wood | 60 | 12 | 2 | 2 | 0.4 | 2 | 2 | 0 | 1 |
| **without transistor** | | | **16** | 13 | **3.3** | **12** | **14** | **9** | **7** |

Transistor had no l12 misses despite its AUPRO loss (-0.137): at this tolerance the loss did not move
the hottest point off the defect.
