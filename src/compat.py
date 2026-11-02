"""Kaggle compatibility shims for anomalib 1.2.0 (Python 3.13 / recent matplotlib).

Call apply() BEFORE importing anomalib. These are environment fixes only; they do
not change any model or metric behaviour.
"""
import sys
from unittest.mock import MagicMock


def apply():
    # anomalib imports imgaug at import time but never uses it in our runs.
    for m in ("imgaug", "imgaug.augmenters"):
        sys.modules[m] = MagicMock()

    # Newer matplotlib removed FigureCanvasAgg.tostring_rgb, which anomalib's
    # visualizer still calls.
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg.tostring_rgb = lambda self: np.asarray(self.buffer_rgba())[..., :3].tobytes()
