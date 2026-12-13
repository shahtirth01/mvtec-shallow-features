"""Write the report's LaTeX tables from the CSVs, and print the numbers quoted in the text.

Usage (repo root): python reports/make_tables.py
"""
import csv
import pathlib
import sys
from statistics import mean, median

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from summarize_results import CONFIGS, load  # noqa: E402

OUT = ROOT / "reports" / "tables"
OUT.mkdir(exist_ok=True)
esc = lambda s: s.replace("_", r"\_")
data = {k: load(p)[0] for k, p in CONFIGS.items()}
p, a, b = data["PaDiM l123"], data["PatchCore l23"], data["PatchCore l12"]
cats = sorted(a)


def table(name, spec, head, rows):
    body = "\n".join(r"\midrule" if r is None else " & ".join(r) + r" \\" for r in rows)
    (OUT / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n")


metrics = ["image_AUROC", "pixel_AUROC", "pixel_AUPRO", "image_F1Score", "image_Accuracy", "pixel_F1Score"]
table("means", "lcrrrrrr", "Config & Seeds & I-AUROC & P-AUROC & AUPRO & I-F1 & I-Acc. & P-F1",
      [[n, str(s)] + [f"{mean(c[m] for c in data[k].values()):.4f}" for m in metrics]
       for n, k, s in [("PaDiM, 1+2+3", "PaDiM l123", 1), ("PatchCore, 2+3", "PatchCore l23", 3),
                       ("PatchCore, 1+2", "PatchCore l12", 2)]])

rows = []
for c in cats:
    rows.append([esc(c), f"{p[c]['pixel_AUPRO']:.3f}", f"{a[c]['pixel_AUPRO']:.3f}", f"{b[c]['pixel_AUPRO']:.3f}"]
                + [f"${b[c][m] - a[c][m]:+.3f}$" for m in ("pixel_AUPRO", "image_AUROC", "pixel_AUROC")])
table("categories", "lrrrrrr", r"Category & PaDiM & PC 2+3 & PC 1+2 & $\Delta$AUPRO & $\Delta$I-AUROC & $\Delta$P-AUROC", rows)

with open(ROOT / "results/analysis_seed42_5cat/per_defect_type.csv", newline="") as f:
    types = list(csv.DictReader(f))
rows, last = [], None
for r in types:
    g = lambda k: float(r[k])
    if last and r["category"] != last:
        rows.append(None)
    last = r["category"]
    rows.append([esc(r["category"]), esc(r["defect_type"]), r["n_defect"], f"{g('img_auroc_l23'):.3f}",
                 f"{g('img_auroc_l12'):.3f}", f"{g('aupro_l23'):.3f}", f"{g('aupro_l12'):.3f}",
                 f"${g('d_aupro'):+.3f}$", f"$[{g('d_aupro_ci_lo'):+.3f}, {g('d_aupro_ci_hi'):+.3f}]$"])
table("types", "llrrrrrrc", r"Category & Defect type & $n$ & I 2+3 & I 1+2 & PRO 2+3 & PRO 1+2 & $\Delta$PRO & 95\% interval", rows)

# numbers quoted in the text
d = {c: b[c]["pixel_AUPRO"] - a[c]["pixel_AUPRO"] for c in cats}
print("mean d", {m: round(mean(b[c][m] - a[c][m] for c in cats), 4) for m in metrics})
print("median dAUPRO", round(median(d.values()), 4), "improved", sum(v > 0 for v in d.values()),
      "excl. transistor", round(mean(v for c, v in d.items() if c != "transistor"), 4))


def rows_of(pattern):
    return {f.name: list(csv.DictReader(open(f, newline=""))) for f in sorted((ROOT / "results").glob(pattern))}


for n in ("l23", "l12"):
    runs = rows_of(f"patchcore_wrn50_{n}_seed*.csv")
    means = [mean(float(r["pixel_AUPRO"]) for r in v) for v in runs.values()]
    rng = {c: [float(r["pixel_AUPRO"]) for v in runs.values() for r in v if r["category"] == c] for c in cats}
    worst = max(rng, key=lambda c: max(rng[c]) - min(rng[c]))
    print(n, "seed means", [round(x, 4) for x in means], "worst category range", worst,
          round(max(rng[worst]) - min(rng[worst]), 4))
    for name, v in runs.items():
        print("  sweep seconds", name, sum(float(r["sec"]) for r in v))
logged = {(n, r["category"]): float(r["pixel_AUPRO"]) for n in ("l23", "l12")
          for r in next(iter(rows_of(f"patchcore_wrn50_{n}_seed42.csv").values()))}
with open(ROOT / "results/analysis_seed42_5cat/aupro_validation.csv", newline="") as f:
    diff = [abs(float(r["mine_raw"]) - logged[(r["cfg"], r["category"])]) for r in csv.DictReader(f)]
print("validation max abs diff", max(diff), "over", len(diff))
