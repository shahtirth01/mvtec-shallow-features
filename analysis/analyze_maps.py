"""Offline analysis of raw anomaly maps saved by src/runner.py (maps=True).

Needs only numpy + scipy (anomalib/torch optional, see --anomalib). Input: a folder of
<tag>_s<seed>_<category>.npz files from BOTH configs (l23 and l12) for the same seed.

Answers three questions, all on the SAME maps and the SAME (224-crop) GT masks:
  1. AUPRO validation: is the l12 - l23 gain the same under every AUPRO implementation?
       csv            value anomalib logged during the run (if --csvs given)
       mine_raw       independent common-threshold PRO on raw maps
       mine_normclamp same, on maps re-normalised and clamped as anomalib's callback does
       anomalib_raw / anomalib_normclamp   anomalib's own AUPRO class (only with --anomalib)
     plus the saturated-pixel fraction after clamping (the mechanism suspect).
  2. Defect-type breakdown: image AUROC, pixel AUROC, AUPRO per defect type (type vs good
     images), l12 - l23 paired bootstrap intervals (descriptive; types have 10-14 images).
  3. Defect size vs gain: per-image z-scored score change (l12 - l23) against log mask area.

Usage:  python analysis/analyze_maps.py --maps DIR --out DIR [--csvs a.csv b.csv] [--anomalib]
        python analysis/analyze_maps.py --selftest
"""
import argparse
import csv
import glob
import os

import numpy as np
from scipy import ndimage
from scipy.integrate import trapezoid
from scipy.stats import rankdata, spearmanr

FPR_LIMIT = 0.3


# ---- loading ------------------------------------------------------------------------------
def load(f):
    z = np.load(f, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    for k in ("tag", "category", "transform"):
        d[k] = str(d[k])
    d["seed"] = int(d["seed"])
    d["cfg"] = "l12" if "l12" in d["tag"] else "l23"
    d["dtype"] = np.array([p.replace("\\", "/").split("/")[-2] for p in d["image_path"]])
    return d


def normclamp(m, thr, mn, mx):
    """What anomalib's min-max callback does: shift threshold to 0.5, scale, clamp to [0, 1]."""
    return np.clip((m - thr) / (mx - mn) + 0.5, 0.0, 1.0).astype(np.float32)


# ---- metrics ------------------------------------------------------------------------------
def auroc(y, s):
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pixel_auroc(maps, masks):
    return auroc(masks.ravel(), maps.ravel())


def aupro(maps, masks, fpr_limit=FPR_LIMIT, nq=20000):
    """Common-threshold PRO (MVTec definition): at each threshold, PRO = mean over connected
    GT regions of the fraction of region pixels >= t; FPR over pixels outside every region.
    8-connected regions per image; area under PRO(FPR) up to fpr_limit, normalised by it.
    Thresholds: nq quantiles of the background scores covering FPR in [0, ~fpr_limit+margin],
    plus one above the global max (FPR = 0)."""
    masks = masks.astype(bool)
    bg = np.sort(maps[~masks])
    regs = []
    for m, g in zip(maps, masks):
        lab, n = ndimage.label(g, structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            regs.append(np.sort(m[lab == i]))
    if not regs or bg.size == 0:
        return np.nan
    lo = max(0.0, 1.0 - fpr_limit - 0.02)
    q = bg[(np.linspace(lo, 1.0, nq) * (bg.size - 1)).astype(np.int64)]
    top = np.nextafter(np.float32(max(bg[-1], max(r[-1] for r in regs))), np.float32(np.inf))
    T = np.unique(np.concatenate([q, [top]]))
    fpr = 1.0 - np.searchsorted(bg, T, side="left") / bg.size
    pro = np.mean([1.0 - np.searchsorted(r, T, side="left") / r.size for r in regs], axis=0)
    return _area(fpr, pro, fpr_limit)


def _area(fpr, pro, fpr_limit=FPR_LIMIT):
    """Area under PRO(FPR) up to fpr_limit, / fpr_limit. Inputs are in threshold-ascending order
    (FPR descending)."""
    f, p = fpr[::-1], pro[::-1]
    k = f <= fpr_limit
    f_cut = np.append(f[k], fpr_limit)
    p_cut = np.append(p[k], np.interp(fpr_limit, f, p))
    return float(trapezoid(p_cut, f_cut) / fpr_limit)


def aupro_anomalib(maps, masks):
    """anomalib's own AUPRO class on the same arrays (CPU; optional, slow)."""
    import torch
    from anomalib.metrics import AUPRO
    m = AUPRO(fpr_limit=FPR_LIMIT)
    for i in range(0, len(maps), 16):
        m.update(torch.from_numpy(maps[i:i + 16]).float(), torch.from_numpy(masks[i:i + 16]).int())
    return float(m.compute())


# ---- 1. AUPRO validation --------------------------------------------------------------------
def read_csv_aupro(paths):
    out = {}
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                cfg = "l12" if "l12" in r["tag"] else "l23"
                out[(cfg, r["category"], int(r["seed"]))] = float(r["pixel_AUPRO"])
    return out


def validation(data, csv_aupro, use_anomalib):
    rows = []
    for (cfg, cat), d in sorted(data.items()):
        raw, gt = d["anomaly_map"], d["gt_mask"]
        nc = normclamp(raw, float(d["pix_thr"]), float(d["pix_min"]), float(d["pix_max"]))
        row = dict(cfg=cfg, category=cat, seed=d["seed"],
                   csv=csv_aupro.get((cfg, cat, d["seed"]), np.nan),
                   mine_raw=aupro(raw, gt), mine_normclamp=aupro(nc, gt),
                   sat_frac_all=float((nc >= 1.0).mean()),
                   sat_frac_gt=float((nc[gt.astype(bool)] >= 1.0).mean()) if gt.any() else np.nan,
                   pix_thr=float(d["pix_thr"]), pix_min=float(d["pix_min"]), pix_max=float(d["pix_max"]),
                   raw_max=float(raw.max()))
        if use_anomalib:
            row["anomalib_raw"] = aupro_anomalib(raw, gt)
            row["anomalib_normclamp"] = aupro_anomalib(nc, gt)
        rows.append(row)
        print(f"[val] {cfg} {cat}: " + " ".join(f"{k}={v:.4f}" for k, v in row.items()
                                                if isinstance(v, float) and k.startswith(("csv", "mine", "anom", "sat"))))
    return rows


def deltas(rows, keys):
    out = []
    by = {(r["cfg"], r["category"]): r for r in rows}
    for cat in sorted({r["category"] for r in rows}):
        if ("l12", cat) in by and ("l23", cat) in by:
            out.append(dict(category=cat, **{f"d_{k}": by[("l12", cat)][k] - by[("l23", cat)][k]
                                              for k in keys if k in by[("l12", cat)]}))
    if out:
        out.append(dict(category="MEAN", **{k: float(np.nanmean([o[k] for o in out])) for k in out[0] if k != "category"}))
    return out


# ---- 2. defect-type breakdown ---------------------------------------------------------------
class Boot:
    """Per-(category, config) statistics precomputed once, so one bootstrap resample of images
    costs a few matrix products instead of re-sorting millions of pixels.

    Everything is a per-image count at a FIXED threshold grid T (quantiles of the category's
    background scores, covering FPR 0.5..1 so every resampled subset reaches FPR 0.3):
      bg_exc[i,k]   background pixels of image i with score >= T[k]      bg_cnt[i] their total
      reg_frac[r,k] fraction of GT region r with score >= T[k]            reg_img[r] its image
    A resample is a weight vector w over images (bincount of drawn indices):
      FPR[k] = (w @ bg_exc)[k] / (w @ bg_cnt);  PRO[k] = weighted mean of reg_frac over regions.
    Pixel AUROC uses fixed-bin histograms of bg / GT pixels per image the same way."""

    def __init__(self, maps, masks, K=3000, nbins=1000):
        masks = masks.astype(bool)
        n = len(maps)
        bg_sorted = np.sort(maps[~masks])
        lo = 0.5
        q = bg_sorted[(np.linspace(lo, 1.0, K) * (bg_sorted.size - 1)).astype(np.int64)]
        top = np.nextafter(np.float32(maps.max()), np.float32(np.inf))
        self.T = T = np.unique(np.concatenate([q, [top]]))
        self.edges = np.quantile(maps.ravel()[::7], np.linspace(0, 1, nbins + 1)[1:-1])
        self.nbins = nbins
        self.bg_exc = np.zeros((n, T.size), np.float64)
        self.bg_cnt = np.zeros(n, np.float64)
        self.bg_hist = np.zeros((n, nbins), np.float64)
        self.fg_hist = np.zeros((n, nbins), np.float64)
        reg_img, reg_frac = [], []
        for i in range(n):
            m, g = maps[i], masks[i]
            bgi = np.sort(m[~g])
            self.bg_cnt[i] = bgi.size
            self.bg_exc[i] = bgi.size - np.searchsorted(bgi, T, side="left")
            self.bg_hist[i] = np.bincount(np.searchsorted(self.edges, bgi), minlength=nbins)
            if g.any():
                self.fg_hist[i] = np.bincount(np.searchsorted(self.edges, m[g]), minlength=nbins)
                lab, nr = ndimage.label(g, structure=np.ones((3, 3)))
                for r in range(1, nr + 1):
                    pr = np.sort(m[lab == r])
                    reg_img.append(i)
                    reg_frac.append(1.0 - np.searchsorted(pr, T, side="left") / pr.size)
        self.reg_img = np.array(reg_img, dtype=np.int64)
        self.reg_frac = np.array(reg_frac, dtype=np.float64).reshape(len(reg_img), T.size)

    def stats(self, w):
        """(AUPRO, pixel AUROC) for the image multiset given by integer weights w (len n)."""
        wr = w[self.reg_img]
        if wr.sum() == 0 or (w @ self.bg_cnt) == 0:
            return np.nan, np.nan
        fpr = (w @ self.bg_exc) / (w @ self.bg_cnt)
        pro = (wr @ self.reg_frac) / wr.sum()
        h0, h1 = w @ self.bg_hist, w @ self.fg_hist
        pauc = float((h1 * (np.cumsum(h0) - h0 + 0.5 * h0)).sum() / (h1.sum() * h0.sum()))
        return _area(fpr, pro), pauc


def type_metrics(d, idx, do_pixel=True):
    lab = (d["label"][idx] == 1).astype(int)
    r = dict(img_auroc=auroc(lab, d["score"][idx]))
    if do_pixel:
        m, g = d["anomaly_map"][idx], d["gt_mask"][idx]
        r["pix_auroc"], r["aupro"] = pixel_auroc(m, g), aupro(m, g)
    return r


def per_type(data, B_img, B_pix, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for cat in sorted({c for (_, c) in data}):
        if ("l12", cat) not in data or ("l23", cat) not in data:
            continue
        a, b = data[("l23", cat)], data[("l12", cat)]
        if not np.array_equal(a["image_path"], b["image_path"]):
            print(f"[type] {cat}: image order differs between configs, skipped")
            continue
        good = np.where(a["label"] == 0)[0]
        n_img = len(a["label"])
        print(f"[type] {cat}: precomputing bootstrap statistics ...", flush=True)
        ba, bb = Boot(a["anomaly_map"], a["gt_mask"]), Boot(b["anomaly_map"], b["gt_mask"])
        for t in sorted(set(a["dtype"]) - {"good"}):
            bad = np.where(a["dtype"] == t)[0]
            idx = np.concatenate([good, bad])
            m23, m12 = type_metrics(a, idx), type_metrics(b, idx)
            w0 = np.bincount(idx, minlength=n_img).astype(np.float64)
            chk = max(abs(ba.stats(w0)[0] - m23["aupro"]), abs(bb.stats(w0)[0] - m12["aupro"]))
            if chk > 0.003:
                print(f"[type] WARNING {cat}/{t}: histogram AUPRO differs from exact by {chk:.4f}")
            # paired bootstrap: same resampled images for both configs
            boots = {"img": [], "pix": []}
            for i in range(max(B_img, B_pix)):
                bi = np.concatenate([rng.choice(good, good.size), rng.choice(bad, bad.size)])
                if i < B_img:
                    boots["img"].append(type_metrics(b, bi, False)["img_auroc"] - type_metrics(a, bi, False)["img_auroc"])
                if i < B_pix:
                    w = np.bincount(bi, minlength=n_img).astype(np.float64)
                    (pa, ua), (pb, ub) = ba.stats(w), bb.stats(w)
                    boots["pix"].append((pb - pa, ub - ua))
            lo_hi = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) if len(v) else (np.nan, np.nan)
            pix = np.array(boots["pix"]) if boots["pix"] else np.zeros((0, 2))
            row = dict(category=cat, defect_type=t, n_defect=int(bad.size), n_good=int(good.size),
                       img_auroc_l23=m23["img_auroc"], img_auroc_l12=m12["img_auroc"],
                       d_img_auroc=m12["img_auroc"] - m23["img_auroc"],
                       d_img_ci_lo=lo_hi(boots["img"])[0], d_img_ci_hi=lo_hi(boots["img"])[1],
                       pix_auroc_l23=m23["pix_auroc"], pix_auroc_l12=m12["pix_auroc"],
                       aupro_l23=m23["aupro"], aupro_l12=m12["aupro"], d_aupro=m12["aupro"] - m23["aupro"],
                       d_aupro_ci_lo=lo_hi(pix[:, 0])[0], d_aupro_ci_hi=lo_hi(pix[:, 0])[1],
                       d_pixauroc_ci_lo=lo_hi(pix[:, 1])[0], d_pixauroc_ci_hi=lo_hi(pix[:, 1])[1])
            rows.append(row)
            print(f"[type] {cat}/{t} (n={bad.size}): dImgAUROC={row['d_img_auroc']:+.3f} "
                  f"[{row['d_img_ci_lo']:+.3f},{row['d_img_ci_hi']:+.3f}] dAUPRO={row['d_aupro']:+.3f} "
                  f"[{row['d_aupro_ci_lo']:+.3f},{row['d_aupro_ci_hi']:+.3f}]")
    return rows


# ---- 3. defect size vs gain -----------------------------------------------------------------
def size_vs_gain(data):
    rows, pooled_d, pooled_a = [], [], []
    z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
    for cat in sorted({c for (_, c) in data}):
        if ("l12", cat) not in data or ("l23", cat) not in data:
            continue
        a, b = data[("l23", cat)], data[("l12", cat)]
        dz = z(b["score"].astype(np.float64)) - z(a["score"].astype(np.float64))
        area = a["gt_mask"].reshape(len(dz), -1).sum(1)
        m = (a["label"] == 1) & (area > 0)
        la = np.log(area[m])
        pooled_d.append(dz[m] - dz[m].mean())          # centre per category before pooling
        pooled_a.append(la - la.mean())
        rho, p = spearmanr(la, dz[m]) if m.sum() > 3 else (np.nan, np.nan)
        rows.append(dict(category=cat, n=int(m.sum()), spearman_rho=float(rho), p=float(p)))
        print(f"[size] {cat}: n={m.sum()} rho(dz, log area)={rho:+.2f} p={p:.3f}")
    if pooled_d:
        rho, p = spearmanr(np.concatenate(pooled_a), np.concatenate(pooled_d))
        rows.append(dict(category="POOLED(centred)", n=int(sum(len(x) for x in pooled_d)),
                         spearman_rho=float(rho), p=float(p)))
        print(f"[size] pooled (category-centred): rho={rho:+.2f} p={p:.3g}")
    return rows


# ---- io / main ------------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path)


def run(maps_dir, out_dir, csvs, use_anomalib, B_img, B_pix):
    os.makedirs(out_dir, exist_ok=True)
    data = {}
    for f in sorted(glob.glob(os.path.join(maps_dir, "*.npz"))):
        d = load(f)
        data[(d["cfg"], d["category"])] = d
    print("loaded", sorted(data))
    val = validation(data, read_csv_aupro(csvs) if csvs else {}, use_anomalib)
    write_csv(f"{out_dir}/aupro_validation.csv", val)
    keys = [k for k in ("csv", "mine_raw", "mine_normclamp", "anomalib_raw", "anomalib_normclamp", "sat_frac_all") if k in val[0]]
    dl = deltas(val, keys)
    write_csv(f"{out_dir}/aupro_delta_by_implementation.csv", dl)
    for r in dl:
        print("[delta]", r["category"], " ".join(f"{k}={v:+.4f}" for k, v in r.items() if k != "category"))
    write_csv(f"{out_dir}/per_defect_type.csv", per_type(data, B_img, B_pix))
    write_csv(f"{out_dir}/size_vs_gain.csv", size_vs_gain(data))


def selftest():
    """Synthetic sanity checks: perfect/random AUPRO, normclamp artefact, end-to-end run."""
    import tempfile
    rng = np.random.default_rng(0)
    H = 64
    gt = np.zeros((40, H, H), np.uint8)
    for i in range(20, 40):
        y, x = rng.integers(8, H - 16, 2)
        gt[i, y:y + 8, x:x + 8] = 1
    perfect = gt.astype(np.float32) + 0.01 * rng.random(gt.shape, dtype=np.float32)
    assert aupro(perfect, gt) > 0.99, aupro(perfect, gt)
    rnd = rng.random(gt.shape, dtype=np.float32)
    v = aupro(rnd, gt)
    assert 0.10 < v < 0.20, v                      # random scores: PRO ~ FPR, area ~ 0.15
    assert abs(pixel_auroc(rnd, gt) - 0.5) < 0.02
    tmp = tempfile.mkdtemp()
    for cfg, sharp in (("l23", 1.0), ("l12", 2.0)):
        for cat in ("toy_a", "toy_b"):
            sig = gt * sharp * 3.0
            m = (rng.normal(0, 1, gt.shape) + sig).astype(np.float32) + 5
            paths = np.array([f"/x/{cat}/test/{'good' if i < 20 else ('t1' if i < 30 else 't2')}/{i:03d}.png" for i in range(40)])
            np.savez_compressed(f"{tmp}/patchcore_wrn50_{cfg}_s42_{cat}.npz", image_path=paths,
                                label=(np.arange(40) >= 20).astype(int), score=m.reshape(40, -1).max(1),
                                anomaly_map=m, gt_mask=gt, image=np.zeros((40, 3, H, H), np.uint8),
                                tag=f"patchcore_wrn50_{cfg}", category=cat, seed=42, transform="t",
                                pix_thr=np.float32(5.5), pix_min=np.float32(m.min()), pix_max=np.float32(m.max()),
                                img_thr=np.float32(0), img_min=np.float32(0), img_max=np.float32(1))
    run(tmp, tmp + "/out", [], False, 50, 50)
    print("selftest OK; outputs in", tmp + "/out")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps")
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--csvs", nargs="*", default=[])
    ap.add_argument("--anomalib", action="store_true", help="also run anomalib's AUPRO class (needs anomalib, slow)")
    ap.add_argument("--b-img", type=int, default=1000)
    ap.add_argument("--b-pix", type=int, default=1000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        run(a.maps, a.out, a.csvs, a.anomalib, a.b_img, a.b_pix)
