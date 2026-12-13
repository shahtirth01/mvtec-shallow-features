# src/

`runner.py`: `CONFIGS` is the source of truth. One run = config x category x seed x transform = one CSV row.
`sweep()` skips rows already in the `out=` file. `compat.py` holds version shims for anomalib 1.2.0.

Use `patchcore_wrn50_l12_ebs3` or `_ebs4` for layers 1+2; the plain `patchcore_wrn50_l12` runs out of memory on a T4.
