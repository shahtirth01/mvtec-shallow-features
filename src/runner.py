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

from . import compat

ROOT = "/kaggle/input/datasets/ipythonx/mvtec-ad"
WORK = "/kaggle/working"
OUT = f"{WORK}/results_v2.csv"

CATS = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
        "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]

# ---- configs: every run is exactly one of these ------------------------------------------
# Layers are always explicit (the old runner logged "None" for defaults).
#
# eval_batch_size is an execution parameter, not an experimental variable: PatchCore scores
# each image independently, so it should not change the metrics. It matters for memory only:
# anomalib builds a (batch x patches) by (coreset size) distance matrix at validation/test.
#   l23: 32 x 784 patches x ~22k coreset  -> ~2 GiB            (fine, kept at 32 = old runs)
#   l12: 32 x 3136 patches x ~66-123k     -> 25-46 GiB per matrix -> CUDA OOM on a 15 GiB T4
#        (seen on Nov 3: "Tried to allocate 30.95 GiB" on grid). With 2 images it is ~2-3 GiB.
CONFIGS = {
    "padim_wrn50_l123": dict(model="padim", backbone="wide_resnet50_2",
                             layers=("layer1", "layer2", "layer3"), eval_batch_size=32),
    "patchcore_wrn50_l23": dict(model="patchcore", backbone="wide_resnet50_2",
                                layers=("layer2", "layer3"),
                                coreset_sampling_ratio=0.1, num_neighbors=9,    # anomalib default
                                eval_batch_size=32),
    "patchcore_wrn50_l12": dict(model="patchcore", backbone="wide_resnet50_2",
                                layers=("layer1", "layer2"),
                                coreset_sampling_ratio=0.1, num_neighbors=9,    # the probe
                                eval_batch_size=2),
    # Equivalence check only (NOT an experiment): identical to patchcore_wrn50_l23 except for
    # eval_batch_size. Its metrics on bottle must match the committed l23 bottle row.
    "patchcore_wrn50_l23_ebs2": dict(model="patchcore", backbone="wide_resnet50_2",
                                     layers=("layer2", "layer3"),
                                     coreset_sampling_ratio=0.1, num_neighbors=9,
                                     eval_batch_size=2),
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

META_COLS = ["tag", "model", "backbone", "layers", "transform", "coreset_ratio", "num_neighbors",
             "eval_bs", "category", "seed", "sec", "anomalib", "torch", "gpu", "git"]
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


# ---- one run -----------------------------------------------------------------------------
def run(cfg_name, category, seed=42, transform="model_default", out=OUT):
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
        dm = MVTec(root=ROOT, category=category, train_batch_size=32,
                   eval_batch_size=cfg["eval_batch_size"],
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
               "eval_bs": cfg["eval_batch_size"],
               "category": category, "seed": seed, "sec": sec,
               "anomalib": anomalib.__version__, "torch": torch.__version__,
               "gpu": torch.cuda.get_device_name(0), "git": _git_short()}
        for c in METRIC_COLS:
            row[c] = round(float(res[c]), 4) if c in res else ""
        append_row(row, out)
        print(row)
        return row
    finally:
        del engine, model, dm, res
        gc.collect()
        torch.cuda.empty_cache()
        purge()
        print("after cleanup:", ram())


def sweep(cfg_name, cats=CATS, seeds=(42,), transform="model_default", out=OUT):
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
                run(cfg_name, c, seed=seed, transform=transform, out=out)
            except Exception as e:
                print(f"FAILED {cfg_name} {c} seed={seed}: {repr(e)[:300]}")
                failed.append((c, seed))
    if failed:
        print("FAILED RUNS (restart kernel, then re-run sweep):", failed)
    return failed
