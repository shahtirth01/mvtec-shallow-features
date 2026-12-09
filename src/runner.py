"""Experiment runner for DSE312 (MVTec AD, anomalib 1.2.0 pinned).

Design rules
- One run = one named config (CONFIGS) x one category x one seed x one transform.
- Every hyper-parameter that matters is written into the CSV row, so a row can be
  reproduced without reading the notebook.
- Resume key is (tag, model, category, seed, layers, transform), so multi-seed and
  multi-config sweeps resume correctly.
- Fixed CSV schema: a mismatching existing file raises instead of being corrupted.

Notebook usage (Kaggle):
    import sys; sys.path.insert(0, "/kaggle/working/mvtec-shallow-features")
    from src import runner
    runner.sweep("patchcore_wrn50_l23", cats=["bottle"], seeds=(42,))
"""
import csv
import gc
import glob
import os
import shutil
import subprocess
import time
import traceback

from . import compat

ROOT = "/kaggle/input/datasets/ipythonx/mvtec-ad"
WORK = "/kaggle/working"
OUT = f"{WORK}/results_v2.csv"
MAPS = f"{WORK}/maps"   # raw anomaly maps (one .npz per config x seed x category)

CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]

# ---- configs: every run is exactly one of these ------------------------------------------
# Layers are always explicit (the old runner logged "None" for defaults).
CONFIGS = {
    "padim_wrn50_l123": dict(model="padim", backbone="wide_resnet50_2",
                             layers=("layer1", "layer2", "layer3")),
    "patchcore_wrn50_l23": dict(model="patchcore", backbone="wide_resnet50_2",
                                layers=("layer2", "layer3"),
                                coreset_sampling_ratio=0.1, num_neighbors=9),   # anomalib default
    "patchcore_wrn50_l12": dict(model="patchcore", backbone="wide_resnet50_2",
                                layers=("layer1", "layer2"),
                                coreset_sampling_ratio=0.1, num_neighbors=9),   # the probe
    "patchcore_wrn50_l12_ebs4": dict(model="patchcore", backbone="wide_resnet50_2",
                                layers=("layer1", "layer2"),
                                coreset_sampling_ratio=0.1, num_neighbors=9, eval_batch_size=4),   # the probe
    "patchcore_wrn50_l12_ebs3": dict(model="patchcore", backbone="wide_resnet50_2",
                                layers=("layer1", "layer2"),
                                coreset_sampling_ratio=0.1, num_neighbors=9, eval_batch_size=3),   # the probe
}

# Defaults read from anomalib 1.2.0 source (configure_transforms):
#   PaDiM     : Resize(256,256) + Normalize                     (no crop)
#   PatchCore : Resize(256,256) + CenterCrop(224,224) + Normalize
# So the two baselines are evaluated on different fields of view unless you override
# `transform`. The layer probe (l23 vs l12) is unaffected because both use the same one.
MODEL_DEFAULT_TRANSFORM = {"padim": "resize256", "patchcore": "resize256_crop224"}

# ---- metrics (dict form so Accuracy is not silently dropped; see note below) ------------
# Names given as plain strings fall back to torchmetrics.<Name>() with no arguments, and
# Accuracy() needs a `task` argument -> anomalib would only log a warning and skip it.
IMAGE_METRICS = {
    "AUROC": {"class_path": "anomalib.metrics.AUROC", "init_args": {}},
    "F1Score": {"class_path": "anomalib.metrics.F1Score", "init_args": {}},
    "Accuracy": {"class_path": "torchmetrics.classification.BinaryAccuracy", "init_args": {}},
}
PIXEL_METRICS = {
    "AUROC": {"class_path": "anomalib.metrics.AUROC", "init_args": {}},
    "F1Score": {"class_path": "anomalib.metrics.F1Score", "init_args": {}},
    # AUPRO = area under the PRO curve up to FPR 0.3 (MVTec paper's PRO; use this in reports).
    "AUPRO": {"class_path": "anomalib.metrics.AUPRO", "init_args": {}},
    # PRO = per-region overlap at ONE fixed threshold. Different quantity; logged for reference.
    "PRO": {"class_path": "anomalib.metrics.PRO", "init_args": {}},
}
METRIC_COLS = ["image_AUROC", "image_F1Score", "image_Accuracy",
               "pixel_AUROC", "pixel_F1Score", "pixel_AUPRO", "pixel_PRO"]

META_COLS = ["tag", "model", "backbone", "layers", "transform", "coreset_ratio", "num_neighbors", "eval_bs",
             "category", "seed", "sec", "anomalib", "torch", "gpu", "git"]
FIELDS = META_COLS + METRIC_COLS
KEY_COLS = ("tag", "model", "category", "seed", "layers", "transform")


# ---- small helpers -----------------------------------------------------------------------
def ram():
    import psutil
    v = psutil.virtual_memory()
    return f"RAM used {v.used / 1e9:.1f} / {v.total / 1e9:.1f} GB"


def purge(work=WORK):
    """Delete checkpoints (a PaDiM WRN-50 one is ~5 GB; disk cap is 19.5 GB)."""
    for d in glob.glob(f"{work}/runs/**/weights", recursive=True):
        shutil.rmtree(d, ignore_errors=True)
    for p in glob.glob(f"{work}/runs/**/*.ckpt", recursive=True):
        try:
            os.remove(p)
        except FileNotFoundError:
            pass


def _git_short():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=os.path.dirname(os.path.abspath(__file__))
                              ).stdout.strip() or "NA"
    except Exception:
        return "NA"


def layers_str(layers):
    return "+".join(layers)


def make_transform(name):
    from torchvision.transforms.v2 import CenterCrop, Compose, Normalize, Resize
    norm = Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if name == "resize256":
        return Compose([Resize((256, 256), antialias=True), norm])
    if name == "resize256_crop224":
        return Compose([Resize((256, 256), antialias=True), CenterCrop((224, 224)), norm])
    raise ValueError(f"unknown transform {name!r}")


# ---- CSV: fixed schema, resume keys ------------------------------------------------------
def read_done(out=OUT):
    if not os.path.exists(out):
        return set()
    with open(out, newline="") as f:
        return {tuple(r[k] for k in KEY_COLS) for r in csv.DictReader(f)}


def row_key(row):
    return tuple(str(row[k]) for k in KEY_COLS)


def append_row(row, out=OUT):
    new = not os.path.exists(out) or os.path.getsize(out) == 0
    if not new:
        with open(out, newline="") as f:
            header = next(csv.reader(f), None)
        if header != FIELDS:
            raise RuntimeError(f"{out} has a different schema than FIELDS; use a new OUT file "
                               f"instead of mixing schemas.")
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


# ---- raw anomaly maps (for figures, AUPRO validation, defect-type analysis) ---------------
def _field(b, *names):
    """Read a field from a dict-style or attribute-style batch."""
    for n in names:
        if isinstance(b, dict) and n in b:
            return b[n]
        if not isinstance(b, dict) and hasattr(b, n):
            return getattr(b, n)
    return None


def _norm_stats(model):
    """anomalib's min-max normalisation constants (threshold, min, max), NaN if unavailable.

    Needed to re-create the normalised+clamped maps the CSV metrics were computed on:
    normalised = clip((x - thr) / (max - min) + 0.5, 0, 1).
    """
    import numpy as np
    out = {}
    for key, thr_attr, nm_key in (("pix", "pixel_threshold", "anomaly_maps"),
                                  ("img", "image_threshold", "pred_scores")):
        try:
            out[f"{key}_thr"] = np.float32(float(getattr(model, thr_attr).value))
        except Exception:
            out[f"{key}_thr"] = np.float32("nan")
        for stat in ("min", "max"):
            try:
                out[f"{key}_{stat}"] = np.float32(float(getattr(model.normalization_metrics[nm_key], stat)))
            except Exception:
                out[f"{key}_{stat}"] = np.float32("nan")
    print("norm stats:", {k: float(v) for k, v in out.items()})
    return out


def save_maps(model, dm, cfg_name, category, seed, tf_name, out_dir=MAPS):
    """Run the fitted model over the test set and store RAW (un-normalised) maps.

    Calls the torch model directly, not Engine.predict: Engine's post-processing
    min-max-normalises AND clamps maps to [0, 1], which destroys the tails that AUPRO
    depends on. Saved per image: path, label, image score, anomaly map (float32: ties matter for AUPRO), GT mask
    (uint8) and the model-input image (uint8, un-normalised) at the transformed resolution.
    """
    import numpy as np
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    model.to("cuda").eval()
    paths, labels, scores, maps, masks, imgs = [], [], [], [], [], []
    with torch.no_grad():
        for i, b in enumerate(dm.test_dataloader()):
            x = _field(b, "image")
            o = model.model(x.to("cuda"))
            if isinstance(o, dict):
                amap = o.get("anomaly_map", o.get("anomaly_maps"))
                sc = o.get("pred_score", o.get("pred_scores"))
            elif hasattr(o, "anomaly_map"):
                amap, sc = o.anomaly_map, o.pred_score
            else:                                  # tuple: tell map and score apart by rank
                amap = next(t for t in o if t.ndim >= 3)
                sc = next(t for t in o if t.ndim <= 1)
            if i == 0:
                print("save_maps: out type", type(o).__name__, "map", tuple(amap.shape),
                      "score", tuple(sc.shape), "image", tuple(x.shape))
            amap = amap.detach().float().cpu()
            if amap.ndim == 4:
                amap = amap[:, 0]
            m = _field(b, "mask", "gt_mask")
            m = torch.zeros(amap.shape) if m is None else m.detach().float().cpu()
            if m.ndim == 4:
                m = m[:, 0]
            paths += list(_field(b, "image_path"))
            labels += [int(v) for v in _field(b, "label")]
            scores += sc.detach().float().cpu().reshape(-1).tolist()
            maps.append(amap.numpy().astype("float32"))
            masks.append((m > 0.5).numpy().astype("uint8"))
            imgs.append((x.cpu() * std + mean).clamp(0, 1).mul(255).round().byte().numpy())
    stats = _norm_stats(model)
    os.makedirs(out_dir, exist_ok=True)
    f = f"{out_dir}/{cfg_name}_s{seed}_{category}.npz"
    np.savez_compressed(f, image_path=np.array(paths), label=np.array(labels),
                        score=np.array(scores, dtype="float32"), anomaly_map=np.concatenate(maps),
                        gt_mask=np.concatenate(masks), image=np.concatenate(imgs),
                        tag=cfg_name, category=category, seed=seed, transform=tf_name, **stats)
    print(f"saved maps: {f} ({os.path.getsize(f) / 1e6:.1f} MB, {len(paths)} test images)")
    return f


# ---- one run -----------------------------------------------------------------------------
def run(cfg_name, category, seed=42, transform="model_default", out=OUT, maps=False):
    compat.apply()
    import torch
    import anomalib
    from lightning.pytorch import seed_everything
    from anomalib.data import MVTec
    from anomalib.engine import Engine
    from anomalib.models import Padim, Patchcore

    cfg = CONFIGS[cfg_name]
    tf_name = MODEL_DEFAULT_TRANSFORM[cfg["model"]] if transform == "model_default" else transform
    seed_everything(seed, workers=True)

    engine = model = dm = res = None
    try:
        dm = MVTec(root=ROOT, category=category, train_batch_size=32, eval_batch_size=cfg.get("eval_batch_size", 32),
                   num_workers=2, transform=make_transform(tf_name))
        if cfg["model"] == "padim":
            model = Padim(backbone=cfg["backbone"], layers=list(cfg["layers"]))
        else:
            model = Patchcore(backbone=cfg["backbone"], layers=cfg["layers"],
                              coreset_sampling_ratio=cfg["coreset_sampling_ratio"],
                              num_neighbors=cfg["num_neighbors"])
        engine = Engine(default_root_dir=f"{WORK}/runs/{cfg_name}/s{seed}/{category}",
                        accelerator="gpu", devices=1,
                        image_metrics=IMAGE_METRICS, pixel_metrics=PIXEL_METRICS)
        t = time.time()
        engine.fit(model=model, datamodule=dm)
        print("after fit:", ram())
        res = engine.test(model=model, datamodule=dm)[0]
        sec = round(time.time() - t)

        missing = [c for c in METRIC_COLS if c not in res]
        if missing:
            print(f"WARNING: metrics missing from engine.test output: {missing}; got {sorted(res)}")
        row = {"tag": cfg_name, "model": cfg["model"], "backbone": cfg["backbone"],
               "layers": layers_str(cfg["layers"]), "transform": tf_name,
               "coreset_ratio": cfg.get("coreset_sampling_ratio", ""),
               "num_neighbors": cfg.get("num_neighbors", ""),
               "eval_bs": cfg.get("eval_batch_size", 32),
               "category": category, "seed": seed, "sec": sec,
               "anomalib": anomalib.__version__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "git": _git_short()}
        for c in METRIC_COLS:
            row[c] = round(float(res[c]), 4) if c in res else ""
        append_row(row, out)
        print(row)
        if maps:   # after the CSV row is safe; a failure here must not lose the metrics
            try:
                save_maps(model, dm, cfg_name, category, seed, tf_name)
            except Exception:
                traceback.print_exc()
                print(f"MAP SAVING FAILED for {cfg_name} {category} (metrics row was kept)")
        return row
    finally:
        del engine, model, dm, res
        gc.collect()
        torch.cuda.empty_cache()
        purge()
        print("after cleanup:", ram())


def sweep(cfg_name, cats=CATS, seeds=(42,), transform="model_default", out=OUT, maps=False):
    """Run missing (config, category, seed) combinations; skip finished ones.

    Per project.md: restart the kernel after any failure (a failed run can leave GPU/RAM
    state behind), then call sweep again; it resumes from the CSV.
    """
    cfg = CONFIGS[cfg_name]
    tf_name = MODEL_DEFAULT_TRANSFORM[cfg["model"]] if transform == "model_default" else transform
    done = read_done(out)
    failed = []
    for seed in seeds:
        for c in cats:
            key = (cfg_name, cfg["model"], c, str(seed), layers_str(cfg["layers"]), tf_name)
            if key in done:
                print("skip (done):", key)
                continue
            try:
                run(cfg_name, c, seed=seed, transform=transform, out=out, maps=maps)
            except Exception as e:
                traceback.print_exc()
                print(f"FAILED {cfg_name} {c} seed={seed}: {repr(e)[:300]}")
                failed.append((c, seed))
    if failed:
        print("FAILED RUNS (restart kernel, then re-run sweep):", failed)
    return failed
