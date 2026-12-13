"""Pilot: can we tell when the layers-1+2 heatmap points at the wrong place?

Run:  python warn_pilot.py --maps <folder of .npz> --out <dir>     (numpy + scipy, CPU)
      python warn_pilot.py --selftest

PROTOCOL (fixed before any miss was counted; do not edit after seeing results)
  Images   : defective images with a non-empty mask after the 224 crop.
  Miss     : argmax of the l12 map is more than TOL=5 px outside the mask (0 px also reported).
  Signal   : 1 - overlap of the top 1% pixels of the l12 and l23 maps. Higher = review first.
  Baselines: random; low l12 image score; l12 top-1% spread around its peak; l12 second peak
             (highest value > 20 px from the peak, divided by the peak). The last two use one model.
  Budget   : ceil(20%) of defective images per category. Ties: expected count.
  Gate     : excluding transistor, >= 10 misses over >= 3 categories. Otherwise STOP (too few).
  Continue : excluding transistor, ALL of
             (a) disagreement catches >= 2 more misses than the best single-model baseline,
             (b) it beats low-score in >= 2 categories and loses in <= 1,
             (c) it beats the random expectation.
             Otherwise STOP. Passing only justifies a frozen test on new categories.
"""
import argparse, csv, glob, math, os, tempfile
import numpy as np
from scipy import ndimage

TOL, TOP, BUDGET, FAR = 5.0, 0.01, 0.20, 20
SIGNALS = ["disagreement", "low_score", "spread", "second_peak"]


def load(folder):
    data = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        z = np.load(f, allow_pickle=False)
        cfg = "l12" if "l12" in str(z["tag"]) else "l23"
        key = (str(z["category"]), int(z["seed"]))
        assert cfg not in data.setdefault(key, {}), f"duplicate {cfg} {key}"
        data[key][cfg] = {k: z[k] for k in ("image_path", "label", "score", "anomaly_map", "gt_mask")}
    return data


def top_set(m):
    k = max(1, round(TOP * m.size))
    return np.argpartition(m.ravel(), -k)[-k:]


def image_row(a, b, mask, score):
    """a = l12 map, b = l23 map."""
    dist = ndimage.distance_transform_edt(mask == 0)
    py, px = np.unravel_index(a.argmax(), a.shape)
    ta, tb = top_set(a), top_set(b)
    ys, xs = np.unravel_index(ta, a.shape)
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    far = (yy - py) ** 2 + (xx - px) ** 2 > FAR ** 2
    d = float(dist[py, px])
    return dict(dist_px=d, miss=int(d > TOL), miss_strict=int(d > 0),
                l23_miss=int(dist[np.unravel_index(b.argmax(), b.shape)] > TOL),
                disagreement=1 - np.intersect1d(ta, tb).size / ta.size,
                low_score=-float(score),
                spread=float(np.hypot(ys - py, xs - px).mean()),
                second_peak=float((a[far].max() - a.min()) / (a.max() - a.min() + 1e-12)))


def expected_caught(risk, miss, k):
    """Misses among the k highest-risk images; ties at the cut are shared evenly."""
    risk, miss = np.asarray(risk), np.asarray(miss)
    cut = np.sort(risk)[::-1][k - 1]
    above, tied = risk > cut, risk == cut
    return float(miss[above].sum() + (k - above.sum()) * miss[tied].mean())


def run(folder, out):
    images, cats = [], []
    for (cat, seed), pair in sorted(load(folder).items()):
        if set(pair) != {"l12", "l23"}:
            print(f"skip {cat} s{seed}: need both configs, have {sorted(pair)}"); continue
        a, b = pair["l12"], pair["l23"]
        name = lambda p: ["/".join(str(x).replace("\\", "/").split("/")[-2:]) for x in p]
        assert name(a["image_path"]) == name(b["image_path"]), f"{cat}: image order differs"
        assert np.array_equal(a["gt_mask"], b["gt_mask"]), f"{cat}: masks differ"
        rows = [dict(category=cat, seed=seed, image=n, **image_row(
                    a["anomaly_map"][i], b["anomaly_map"][i], a["gt_mask"][i], a["score"][i]))
                for i, n in enumerate(name(a["image_path"]))
                if a["label"][i] == 1 and a["gt_mask"][i].any()]
        lost = int((a["label"] == 1).sum()) - len(rows)
        images += rows
        miss = [r["miss"] for r in rows]
        k = math.ceil(BUDGET * len(rows))
        c = dict(category=cat, seed=seed, n_defective=len(rows), cropped_out=lost, reviewed=k,
                 misses=sum(miss), misses_strict=sum(r["miss_strict"] for r in rows),
                 l23_misses=sum(r["l23_miss"] for r in rows), random=k * sum(miss) / len(rows))
        for s in SIGNALS:
            c[s] = expected_caught([r[s] for r in rows], miss, k)
        cats.append(c)
    assert cats, "no complete l12/l23 pairs found"
    os.makedirs(out, exist_ok=True)
    for fn, rows in (("per_image.csv", images), ("per_category.csv", cats)):
        with open(os.path.join(out, fn), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    cols = ["n_defective", "reviewed", "misses", "l23_misses", "random"] + SIGNALS
    print(f"\n{'category':<12}" + "".join(f"{c[:12]:>13}" for c in cols))
    for c in cats:
        print(f"{c['category']:<12}" + "".join(f"{c[k]:>13.1f}" for k in cols))
    verdict = decide(cats)
    print("\n" + verdict)
    with open(os.path.join(out, "verdict.txt"), "w") as f:
        f.write(verdict + "\n")
    return cats, verdict


def decide(cats):
    if len({c["seed"] for c in cats}) != 1:
        return "NO VERDICT: run one seed at a time."
    rest = [c for c in cats if c["category"] != "transistor"]
    total = {k: sum(c[k] for c in rest) for k in ["misses", "random"] + SIGNALS}
    with_miss = sum(c["misses"] > 0 for c in rest)
    head = "Without transistor: " + ", ".join(f"{k}={v:.1f}" for k, v in total.items())
    if total["misses"] < 10 or with_miss < 3:
        return head + "\nSTOP: too few misses to test the idea (not evidence that it fails)."
    best = max(total[s] for s in SIGNALS[1:])
    wins = sum(c["disagreement"] > c["low_score"] + 1e-9 for c in rest)
    losses = sum(c["disagreement"] < c["low_score"] - 1e-9 for c in rest)
    ok = (total["disagreement"] - best >= 2 - 1e-9 and wins >= 2 and losses <= 1
          and total["disagreement"] > total["random"])
    return head + f"\nvs low score: wins {wins}, losses {losses}\n" + (
        "PASS: freeze the rule and test on new categories." if ok else "STOP: rule not met.")


def selftest():
    """Planted case: whenever l12 misses, l23 points elsewhere, so disagreement must catch them."""
    tmp, rng = tempfile.mkdtemp(), np.random.default_rng(0)
    yy, xx = np.mgrid[:96, :96]
    blob = lambda y, x: np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 50).astype(np.float32)
    for cat in ("a", "b", "c", "d"):
        n = 30
        mask = np.zeros((n, 96, 96), np.uint8); mask[:, 20:32, 20:32] = 1
        l12 = np.stack([blob(75, 75) if i < 4 else blob(26, 26) for i in range(n)])
        l23 = np.stack([blob(26, 26) for _ in range(n)])
        for cfg, m in (("l12", l12), ("l23", l23)):
            np.savez(f"{tmp}/{cfg}_{cat}.npz", tag=cfg, category=cat, seed=42, anomaly_map=m, gt_mask=mask,
                     image_path=np.array([f"x/t/{i:03d}.png" for i in range(n)]),
                     label=np.ones(n, int), score=rng.random(n))
    cats, verdict = run(tmp, tmp + "/out")
    assert all(c["misses"] == 4 and c["disagreement"] == 4 and c["l23_misses"] == 0 for c in cats)
    assert "PASS" in verdict
    assert expected_caught([1, 1, 1, 1], [1, 0, 0, 0], 2) == 0.5
    print("selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps"); ap.add_argument("--out", default="warn_out"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a.maps, a.out)
