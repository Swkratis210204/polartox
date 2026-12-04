"""
polartox.criteria -- the split criteria a Polarized Tree can use.

A Polarized Tree splits a node on the dimension whose split scores best. The paper's score is PEG
(five formulations); this module also holds five established scores, so that any of them can be plugged
into the same tree and compared on equal terms (see modules/criteria_comparison):

    "peg_harmonic", "peg_weighted", "peg_max", "peg_min", "peg_mean"   the five PEG formulations
    "variance_reduction"   CART regression: variance of the node minus the size-weighted variance of the subgroups
    "jsd"                  size-weighted generalised Jensen-Shannon divergence (= the entropy information gain of ID3)
    "wasserstein"          size-weighted 1-Wasserstein distance between each subgroup and the node (ordered scale)
    "gain_ratio"           C4.5: information gain divided by the split information
    "kl"                   size-weighted KL(subgroup || node), add-one smoothed

Every criterion has the same signature, ``score(node, groups) -> (gain, spread)``:

    node    the rating histogram of the node (counts per rating, length = scale)
    groups  a list with the rating histogram of each subgroup the split would create
    gain    how good the split is (all built-in gains are scaled to about 0..1)
    spread  the node's own disagreement on the same scale; with ``relative_h=True`` a node splits when
            gain / spread exceeds h, the analogue of PEG / nDFU

Use it with the tree, the pipeline or the comparison:

    PolarizedTree.build(data, dims, ..., criterion="jsd", h=0.02, relative_h=False)
    PolarizedTreesPipeline(..., criterion="kl", h=0.02, relative_h=False)
    PEGComparison(corpora, dims, scale, variants=["min", "weighted", "jsd", "kl"])

and register your own:

    from polartox.criteria import register_criterion
    register_criterion("my_score", my_function, label="My score", h=0.1, relative_h=True)

The thresholds stored with the built-in criteria are the ones used in the paper's comparison: the five PEG
formulations share the selected configuration (h = 0.20, relative), and each of the other criteria has the
threshold tuned on the ten synthetic corpora A to J by the recovery of the planted dimensions (mean Jaccard,
the measure of Section 5), because variance and entropy are on other scales than nDFU.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from polartox.polarized_tree import PEG_VARIANTS, _combine_peg, _ndfu_from_counts

__all__ = [
    "Criterion", "register_criterion", "get_criterion", "available_criteria", "criteria_table",
    "peg_score", "variance_reduction", "jsd", "wasserstein", "gain_ratio", "kl_from_node",
]


# ---------------------------------------------------------------------
# PEG, as a criterion
# ---------------------------------------------------------------------

class _PegScore:
    """PEG of one formulation, computed from rating histograms (a class, not a closure, so that a pipeline
    that holds it can be pickled)."""

    def __init__(self, variant, beta=1.0):
        self.variant, self.beta = variant, beta

    def __call__(self, node, groups):
        n = int(node.sum())
        nd = _ndfu_from_counts(tuple(int(c) for c in node), n)
        sizes = {i: int(g.sum()) for i, g in enumerate(groups)}
        group_ndfus = {i: _ndfu_from_counts(tuple(int(c) for c in g), sizes[i]) for i, g in enumerate(groups)}
        return _combine_peg(nd, group_ndfus, sizes, n, self.variant, self.beta), nd


def peg_score(variant, beta=1.0):
    """The PEG formulation `variant` ("max", "weighted", "min", "mean" or "harmonic") as ``score(node, groups)``."""
    if variant not in PEG_VARIANTS:
        raise ValueError(f"variant must be one of {PEG_VARIANTS}, got {variant!r}")
    return _PegScore(variant, beta)


# ---------------------------------------------------------------------
# The established criteria
# ---------------------------------------------------------------------

def _entropy(c):
    p = c / c.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _var(c, r):
    n = c.sum()
    m = (c * r).sum() / n
    return float((c * (r - m) ** 2).sum() / n)


def variance_reduction(node, groups):
    """CART regression: Var(node) - sum_g w_g Var(g) on the ratings 1..K, divided by the largest possible variance."""
    r = np.arange(1, len(node) + 1)
    top = (len(node) - 1) ** 2 / 4
    n = node.sum()
    within = sum(c.sum() / n * _var(c, r) for c in groups)
    v = _var(node, r)
    return (v - within) / top, v / top


def jsd(node, groups):
    """Size-weighted generalised Jensen-Shannon divergence = H(node) - sum w_g H(g), in bits, scaled by log2(scale).
    With size weights this is exactly the entropy information gain."""
    n = node.sum()
    top = np.log2(len(node))
    h = _entropy(node)
    return (h - sum(c.sum() / n * _entropy(c) for c in groups)) / top, h / top


def wasserstein(node, groups):
    """sum_g w_g W1(subgroup g, node) on the ordered scale (W1 = sum of |CDF difference|), scaled by scale - 1.
    The node's own spread is the mean distance to its median."""
    k = len(node)
    n = node.sum()
    cdf = np.cumsum(node / n)
    gain = sum(c.sum() / n * np.abs(np.cumsum(c / c.sum()) - cdf)[:-1].sum() for c in groups) / (k - 1)
    med = int(np.searchsorted(cdf, 0.5)) + 1
    spread = float(((node / n) * np.abs(np.arange(1, k + 1) - med)).sum() / (k - 1))
    return gain, spread


def gain_ratio(node, groups):
    """C4.5 gain ratio = information gain / split information (the entropy of how the split divides the annotators).
    The information gain is divided by log2(scale) so it is on a 0..1 scale like the other scores: a constant
    factor, which cannot change which dimension wins at a node, it only rescales the threshold."""
    k = len(node)
    n = node.sum()
    w = np.array([c.sum() for c in groups], float) / n
    top = np.log2(k)
    h = _entropy(node)
    info_gain = h - sum(wi * _entropy(c) for wi, c in zip(w, groups))
    split_info = float(-(w * np.log2(w)).sum())
    if split_info <= 0:
        return 0.0, h / top
    return (info_gain / top) / split_info, h / top


def kl_from_node(node, groups):
    """Size-weighted mean of KL(subgroup || node), add-one smoothed so that nothing is log(0); in bits, scaled by
    log2(scale). Without smoothing this is exactly the information gain (the same quantity as the size-weighted JSD)."""
    k = len(node)
    n = node.sum()
    top = np.log2(k)
    p_node = (node + 1) / (n + k)
    total = 0.0
    for c in groups:
        p = (c + 1) / (c.sum() + k)
        total += c.sum() / n * float((p * np.log2(p / p_node)).sum())
    return total / top, _entropy(node) / top


# ---------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class Criterion:
    """A split criterion and what goes with it.

    name        registry key ("jsd")
    label       display name ("JSD (= entropy gain)"); the tables of the comparison use it
    score       score(node, groups) -> (gain, spread)
    family      "peg", "classical" or "custom"
    h, relative_h   the threshold used in the paper's comparison (None: no recommendation)
    peg_variant, peg_beta   set for the PEG criteria: the tree then runs its own, faster PEG code (same numbers)
    """
    name: str
    label: str
    score: Callable
    description: str = ""
    family: str = "custom"
    h: Optional[float] = None
    relative_h: Optional[bool] = None
    peg_variant: Optional[str] = None
    peg_beta: float = 1.0


_REGISTRY = {}


def register_criterion(name, score, label=None, description="", family="custom", h=None, relative_h=None, overwrite=False):
    """Add a criterion to the registry and return it. `score(node, groups)` must return `(gain, spread)`;
    `h` and `relative_h` are its recommended threshold (used by PEGComparison, which cannot reuse PEG's h for a
    score on another scale)."""
    if not callable(score):
        raise TypeError("score must be callable: score(node, groups) -> (gain, spread)")
    if name in _REGISTRY and not overwrite:
        raise ValueError(f"criterion {name!r} already exists; pass overwrite=True to replace it")
    crit = Criterion(name=name, label=label or name, score=score, description=description, family=family,
                     h=h, relative_h=relative_h)
    _REGISTRY[name] = crit
    return crit


def _builtin():
    peg_text = {
        "harmonic": "harmonic mean of the max, weighted and min comparisons of nDFU",
        "weighted": "|nDFU(node) - sum_g w_g nDFU(g)|",
        "max": "|nDFU(node) - max_g nDFU(g)|, the most polarized subgroup",
        "min": "|nDFU(node) - min_g nDFU(g)|, the least polarized subgroup",
        "mean": "arithmetic mean of the max, weighted and min comparisons",
    }
    for variant in ("harmonic", "weighted", "max", "min", "mean"):
        _REGISTRY[f"peg_{variant}"] = Criterion(
            name=f"peg_{variant}", label=f"PEG {variant}", score=_PegScore(variant), description=peg_text[variant],
            family="peg", h=0.20, relative_h=True, peg_variant=variant)
    for name, label, fn, h, relative, text in (
        ("variance_reduction", "Variance reduction", variance_reduction, 0.05, True, "Var(node) - sum_g w_g Var(g)"),
        ("jsd", "JSD (= entropy gain)", jsd, 0.02, False,
         "size-weighted generalised Jensen-Shannon divergence; with size weights this is the entropy information gain"),
        ("wasserstein", "Wasserstein", wasserstein, 0.30, True, "sum_g w_g W1(subgroup g, node) on the ordered scale"),
        ("gain_ratio", "Gain ratio (C4.5)", gain_ratio, 0.02, False, "information gain divided by the split information"),
        ("kl", "KL from node", kl_from_node, 0.02, False, "sum_g w_g KL(subgroup g || node), add-one smoothing"),
    ):
        _REGISTRY[name] = Criterion(name=name, label=label, score=fn, description=text, family="classical",
                                    h=h, relative_h=relative)


_builtin()


def get_criterion(spec):
    """A Criterion from a registered name or label, a Criterion, or a bare function ``score(node, groups)``."""
    if isinstance(spec, Criterion):
        return spec
    if isinstance(spec, str):
        if spec in _REGISTRY:
            return _REGISTRY[spec]
        for crit in _REGISTRY.values():
            if crit.label.lower() == spec.lower():
                return crit
        raise ValueError(f"unknown criterion {spec!r}; available: {sorted(_REGISTRY)}")
    if callable(spec):
        return Criterion(name=getattr(spec, "__name__", "custom"), label=getattr(spec, "__name__", "custom"), score=spec)
    raise TypeError("criterion must be a registered name, a Criterion or a function score(node, groups) -> (gain, spread)")


def available_criteria(family=None):
    """The registered names (optionally of one family: "peg", "classical" or "custom")."""
    return [n for n, c in _REGISTRY.items() if family is None or c.family == family]


def criteria_table():
    """The registry as a DataFrame: name, label, family, recommended threshold and what it scores."""
    return pd.DataFrame([
        dict(name=c.name, label=c.label, family=c.family, h=c.h,
             threshold_form=None if c.relative_h is None else ("relative" if c.relative_h else "absolute"),
             description=c.description)
        for c in _REGISTRY.values()
    ]).set_index("name")
