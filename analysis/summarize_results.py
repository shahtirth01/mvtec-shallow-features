"""Rebuild the headline tables from the CSVs in results/. Standard library only.

Usage: python analysis/summarize_results.py
"""
import csv
import pathlib
from statistics import mean

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"
METRICS = ["image_AUROC", "pixel_AUROC", "pixel_AUPRO", "image_F1Score", "image_Accuracy", "pixel_F1Score"]
CONFIGS = {"PaDiM l123": "padim_wrn50_l123_seed*_v2.csv",
           "PatchCore l23": "patchcore_wrn50_l23_seed*.csv",
           "PatchCore l12": "patchcore_wrn50_l12_seed*.csv"}


def load(pattern):
    """{category: {metric: mean over seeds}}, number of seeds."""
    files = sorted(RESULTS.glob(pattern))
    runs = {}
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                runs.setdefault(r["category"], []).append(r)
    assert len(runs) == 15 and all(len(v) == len(files) for v in runs.values()), f"incomplete: {pattern}"
    return {c: {m: mean(float(r[m]) for r in v) for m in METRICS} for c, v in runs.items()}, len(files)


def main():
    data = {name: load(p) for name, p in CONFIGS.items()}
    print("Mean over 15 categories\n")
    print(f"{'config':<15}{'seeds':>6}" + "".join(f"{m:>16}" for m in METRICS))
    for name, (cats, n) in data.items():
        print(f"{name:<15}{n:>6}" + "".join(f"{mean(c[m] for c in cats.values()):>16.4f}" for m in METRICS))
    a, b = data["PatchCore l23"][0], data["PatchCore l12"][0]
    print("\nlayers 1+2 minus layers 2+3\n")
    cols = ["pixel_AUPRO", "image_AUROC", "pixel_AUROC"]
    print(f"{'category':<12}" + "".join(f"{m:>14}" for m in cols))
    for c in sorted(a):
        print(f"{c:<12}" + "".join(f"{b[c][m] - a[c][m]:>+14.3f}" for m in cols))
    print(f"\nAUPRO improves in {sum(b[c]['pixel_AUPRO'] > a[c]['pixel_AUPRO'] for c in a)}/15 categories")


if __name__ == "__main__":
    main()
