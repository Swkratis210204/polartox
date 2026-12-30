"""Shared helpers for the AU and apunim comparisons (uses polartox read-only, changes nothing in it).

The data, the polarized texts, the minimum group size and the trees are exactly those of the paper's
DICES experiments (selected configuration of scripts/runtime_benchmark.py).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import runtime_benchmark as rb
from polartox.polarized_tree import _ndfu_from_counts

DIMS = rb.DICES_DIMS
SCALE = rb.DICES_SCALE
DATASETS = ["dices_350", "dices_990"]
FORMS = [("min", "min"), ("mean", "mean"), ("max", "max"), ("wavg", "weighted"), ("harm", "harmonic")]


def ndfu(ratings):
    r = np.asarray(ratings, dtype=int)
    return _ndfu_from_counts(tuple(np.bincount(r, minlength=SCALE + 1)[1:].tolist()), len(r))


def load(ds):
    return rb.load_dices(ROOT / "datasets" / f"{ds}.csv")


def polarized_texts(ds, form="harmonic"):
    """(data, pipeline, [(text_id, frame, min_group_size)]) for the polarized texts of one dataset."""
    data = load(ds)
    pipe = rb.pipeline(form, DIMS, SCALE, rb.DICES_THETA_POLE)
    ids = pipe.filter_polarized_texts(data)
    out = []
    for t in ids:
        g = data[data.text_id == t].reset_index(drop=True)
        out.append((t, g, pipe._min_size_for(len(g))))
    return data, pipe, out


def trees(ds, form):
    data = load(ds)
    pipe = rb.pipeline(form, DIMS, SCALE, rb.DICES_THETA_POLE)
    ids = pipe.filter_polarized_texts(data)
    return pipe.build_all_trees(data, ids)
