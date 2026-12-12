"""One figure: a defect type where layers 1+2 localize better, and one where they fail.

Usage: python analysis/make_figure.py --maps <folder of .npz> --out reports/fig_success_failure.png
Needs numpy, scipy, matplotlib.

The image shown for each type is the MEDIAN one by per-image pixel AUROC difference (l12 - l23),
not the most dramatic one. The two types were chosen after seeing the results (see per_defect_type.csv).
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_maps import auroc, load, normclamp

CASES = [("wood", "scratch", "layers 1+2 better"), ("transistor", "cut_lead", "layers 1+2 worse")]
SEED = 42


def median_image(a, b, defect):
    idx = [i for i in np.where(a["dtype"] == defect)[0] if a["gt_mask"][i].any()]
    d = [auroc(b["gt_mask"][i].ravel(), b["anomaly_map"][i].ravel())
         - auroc(a["gt_mask"][i].ravel(), a["anomaly_map"][i].ravel()) for i in idx]
    return idx[int(np.argsort(d)[len(d) // 2])]


def main(maps_dir, out, cases=CASES):
    data = {}
    for f in glob.glob(os.path.join(maps_dir, "*.npz")):
        d = load(f)
        if d["seed"] == SEED:
            data[(d["cfg"], d["category"])] = d
    fig, axes = plt.subplots(len(cases), 3, figsize=(9, 3.2 * len(cases)), squeeze=False)
    for row, (cat, defect, note) in zip(axes, cases):
        a, b = data[("l23", cat)], data[("l12", cat)]
        assert [os.path.basename(p) for p in a["image_path"]] == [os.path.basename(p) for p in b["image_path"]]
        i = median_image(a, b, defect)
        image = a["image"][i].transpose(1, 2, 0)
        for ax, title, d in zip(row, ["input", "layers 2+3", "layers 1+2"], [None, a, b]):
            ax.imshow(image)
            if d is not None:
                heat = normclamp(d["anomaly_map"][i], float(d["pix_thr"]), float(d["pix_min"]), float(d["pix_max"]))
                ax.imshow(heat, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
            ax.contour(a["gt_mask"][i], levels=[0.5], colors="cyan", linewidths=1.2)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(f"{cat} / {defect}\n{note}")
    fig.text(0.5, 0.005, "cyan: ground-truth defect", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", required=True)
    ap.add_argument("--out", default="reports/fig_success_failure.png")
    args = ap.parse_args()
    main(args.maps, args.out)
