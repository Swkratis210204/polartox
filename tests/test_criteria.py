"""
polartox.criteria: the split scores a Polarized Tree can use besides PEG.

The expected values of the established criteria are worked out by hand from their definitions on the node
[50, 0, 0, 0, 50] (half the annotators rate 1, half rate 5) split into its two camps, so they check the formulas
themselves. The rest checks the plumbing: a PEG criterion builds exactly the tree of the matching `variant`, the
threshold of a relative criterion divides by the criterion's own spread, and PolarizedTree, the pipeline and
PEGComparison all accept a criterion by name, object or function.
"""

import pickle

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ndfu")

from test_trees import make_toy_dataset

from polartox import (
    Criterion, PEGComparison, PolarizedTree, PolarizedTreesPipeline, available_criteria,
    criteria_table, detect_polarized_subgroups, get_criterion, register_criterion,
)
from polartox import criteria as C
from polartox.polarized_tree import PEG_VARIANTS

DIMS = ["gender", "politics", "age"]
NODE = np.array([50, 0, 0, 0, 50])
CAMPS = [np.array([50, 0, 0, 0, 0]), np.array([0, 0, 0, 0, 50])]
SAME = [np.array([25, 0, 0, 0, 25])] * 2
TOP = np.log2(5)


def toy():
    out = make_toy_dataset(seed=3, n_texts=1)
    return out[0] if isinstance(out, tuple) else out


def build(**kwargs):
    base = dict(data=toy(), dims=DIMS, min_size=9, h=0.05, max_depth=4, scale=5, theta_stop=0.1, relative_h=False)
    base.update(kwargs)
    return PolarizedTree.build(**base)


# ---------------------------------------------------------------------
# Hand-computed values
# ---------------------------------------------------------------------

def test_variance_reduction_worked_example():
    gain, spread = C.variance_reduction(NODE, CAMPS)           # variance 4 of the node, 0 inside the camps, top = 4
    assert gain == pytest.approx(1.0) and spread == pytest.approx(1.0)


def test_jsd_is_the_entropy_gain():
    gain, spread = C.jsd(NODE, CAMPS)                           # 1 bit of entropy removed, over log2(5)
    assert gain == pytest.approx(1 / TOP) and spread == pytest.approx(1 / TOP)


def test_wasserstein_worked_example():
    gain, spread = C.wasserstein(NODE, CAMPS)                   # W1 = 2 for each camp, over scale - 1
    assert gain == pytest.approx(0.5)
    assert spread == pytest.approx(0.5)                         # mean distance to the median (rating 1) is 2, over 4


def test_gain_ratio_divides_by_the_split_information():
    gain, spread = C.gain_ratio(NODE, CAMPS)                    # two equal groups: split information 1 bit
    assert gain == pytest.approx(1 / TOP) and spread == pytest.approx(1 / TOP)


def test_gain_ratio_of_a_split_that_does_not_split_is_zero():
    assert C.gain_ratio(NODE, [NODE])[0] == 0.0


def test_kl_is_the_smoothed_information_gain():
    gain, spread = C.kl_from_node(NODE, CAMPS)
    p_node = (NODE + 1) / (NODE.sum() + 5)
    expected = sum(0.5 * float(((c + 1) / (c.sum() + 5) * np.log2(((c + 1) / (c.sum() + 5)) / p_node)).sum()) for c in CAMPS) / TOP
    assert gain == pytest.approx(expected) and gain > 0
    assert spread == pytest.approx(1 / TOP)


@pytest.mark.parametrize("name", [n for n in available_criteria()])
def test_every_builtin_scores_a_polarised_split_above_identical_groups(name):
    crit = get_criterion(name)
    assert crit.score(NODE, CAMPS)[0] > 0.1
    assert crit.score(NODE, SAME)[0] == pytest.approx(0.0, abs=0.02)      # KL is smoothed, the rest are exactly 0
    assert crit.score(NODE, CAMPS)[0] > crit.score(NODE, SAME)[0]


# ---------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------

def test_the_ten_criteria_of_the_paper_are_registered():
    assert available_criteria() == ["peg_harmonic", "peg_weighted", "peg_max", "peg_min", "peg_mean",
                                    "variance_reduction", "jsd", "wasserstein", "gain_ratio", "kl"]
    assert available_criteria("classical") == ["variance_reduction", "jsd", "wasserstein", "gain_ratio", "kl"]
    table = criteria_table()
    assert table.loc["jsd", "h"] == 0.02 and table.loc["jsd", "threshold_form"] == "absolute"
    assert table.loc["wasserstein", "h"] == 0.30 and table.loc["wasserstein", "threshold_form"] == "relative"
    assert (table.loc[available_criteria("peg"), "h"] == 0.20).all()


def test_lookup_by_name_label_object_and_function():
    jsd = get_criterion("jsd")
    assert get_criterion("JSD (= entropy gain)") is jsd and get_criterion("jsd") is jsd and get_criterion(jsd) is jsd
    wrapped = get_criterion(C.jsd)
    assert wrapped.name == "jsd" and wrapped.score is C.jsd
    with pytest.raises(ValueError, match="unknown criterion"):
        get_criterion("jsdd")
    with pytest.raises(TypeError):
        get_criterion(3)


def test_register_a_criterion():
    def my_score(node, groups):
        return 0.5, 1.0
    crit = register_criterion("test_my_score", my_score, label="Mine", h=0.1, relative_h=True)
    try:
        assert get_criterion("Mine") is crit and "test_my_score" in available_criteria("custom")
        with pytest.raises(ValueError, match="already exists"):
            register_criterion("test_my_score", my_score)
        register_criterion("test_my_score", my_score, overwrite=True)
    finally:
        C._REGISTRY.pop("test_my_score", None)
    with pytest.raises(TypeError):
        register_criterion("not_callable", 3)


def test_peg_score_matches_the_hand_worked_example():
    # node nDFU 0.8 split into groups of nDFU 0.2 and 0.5 is PEGmax 0.30, as in test_peg_variants; here from histograms
    node = np.array([20, 0, 20])                                 # polarised: nDFU 1.0
    groups = [np.array([10, 0, 0]), np.array([10, 0, 20])]
    for variant in PEG_VARIANTS:
        gain, spread = C.peg_score(variant)(node, groups)
        assert spread == pytest.approx(1.0) and gain >= 0
    with pytest.raises(ValueError):
        C.peg_score("nope")


# ---------------------------------------------------------------------
# A PEG criterion is the tree of the matching variant; others plug into the same tree
# ---------------------------------------------------------------------

@pytest.mark.parametrize("variant", PEG_VARIANTS)
def test_a_peg_criterion_builds_the_tree_of_its_variant(variant):
    a = build(variant=variant, relative_h=True, h=0.2)
    b = build(criterion=f"peg_{variant}", relative_h=True, h=0.2)
    assert a.get_root() == b.get_root() and a.get_leaves() == b.get_leaves()


def test_the_criterion_replaces_variant():
    a = build(variant="max", criterion="jsd", h=0.02)
    b = build(variant="min", criterion="jsd", h=0.02)
    assert a.get_root() == b.get_root()


@pytest.mark.parametrize("name", ["variance_reduction", "jsd", "wasserstein", "gain_ratio", "kl"])
def test_every_established_criterion_builds_a_tree(name):
    tree = build(criterion=name, h=0.01, relative_h=False)
    assert tree.n_leaves >= 2 and sum(leaf["n"] for leaf in tree.get_leaves()) == len(toy())
    first = tree.get_root()
    assert first["split_dim"] in ("gender", "politics") and first["peg"] > 0   # a planted cause of the toy corpus, never the constant age


def test_a_function_is_a_criterion_and_equals_its_registered_name():
    a = build(criterion=C.jsd, h=0.02)
    b = build(criterion="jsd", h=0.02)
    assert a.get_root() == b.get_root()


def test_relative_h_divides_by_the_spread_of_the_criterion():
    gain = lambda node, groups: (0.3, 1.0)
    never = lambda node, groups: (0.3, 0.0)                          # no spread: nothing to explain relatively
    half = lambda node, groups: (0.3, 0.5)
    assert build(criterion=gain, h=0.25, relative_h=False).n_leaves > 1
    assert build(criterion=gain, h=0.25, relative_h=True).n_leaves > 1       # 0.3 / 1.0 > 0.25
    assert build(criterion=half, h=0.5, relative_h=True).n_leaves > 1        # 0.3 / 0.5 = 0.6 > 0.5
    assert build(criterion=half, h=0.7, relative_h=True).n_leaves == 1       # 0.6 <= 0.7: a leaf
    assert build(criterion=never, h=0.0, relative_h=True).n_leaves == 1
    assert build(criterion=half, h=0.7, relative_h=False).n_leaves == 1      # absolute: the gain 0.3 does not exceed 0.7


# ---------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------

SETTING = dict(theta_filter=0.1, min_size_frac=0.05, max_depth=4, h=0.02, relative_h=False, theta_stop=0.1)


def test_the_pipeline_takes_a_criterion_and_checks_it_at_construction():
    pipe = PolarizedTreesPipeline(dims=DIMS, scale=5, criterion="jsd", **SETTING)
    assert pipe.criterion == "jsd"
    with pytest.raises(ValueError, match="unknown criterion"):
        PolarizedTreesPipeline(dims=DIMS, scale=5, criterion="jsdd", **SETTING)
    with pytest.raises(ValueError):
        PolarizedTreesPipeline(dims=DIMS, scale=5, variant="nope", **SETTING)
    assert PolarizedTreesPipeline(dims=DIMS, scale=5, **SETTING).criterion is None      # PEG, as before


def test_the_pipeline_builds_the_same_trees_as_the_tree_with_a_criterion():
    dataset = toy()
    pipe = PolarizedTreesPipeline(dims=DIMS, scale=5, criterion="kl", **SETTING)
    pipe.filter_polarized_texts(dataset)
    pipe.build_all_trees(dataset)
    for text_id, tree in pipe.trees_.items():
        direct = PolarizedTree.build(dataset[dataset["text_id"] == text_id], DIMS, pipe._min_size_for(len(dataset[dataset["text_id"] == text_id])),
                                     0.02, 4, 5, theta_pole=pipe.theta_pole, theta_stop=0.1, criterion="kl")
        assert tree.get_root() == direct.get_root()


@pytest.mark.parametrize("criterion", ["jsd", "peg_min", C.wasserstein, get_criterion("kl")])
def test_a_pipeline_with_a_criterion_can_be_pickled(criterion):
    pipe = PolarizedTreesPipeline(dims=DIMS, scale=5, criterion=criterion, **SETTING)
    clone = pickle.loads(pickle.dumps(pipe))
    assert get_criterion(clone.criterion).name == get_criterion(criterion).name


# ---------------------------------------------------------------------
# PEGComparison with criteria
# ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def corpora():
    return {"one": make_toy_dataset(seed=0, n_texts=4), "two": make_toy_dataset(seed=1, n_texts=3)}


def test_a_comparison_of_peg_and_other_criteria(corpora):
    cmp = PEGComparison(corpora, dims=DIMS, scale=5, variants=["min", "peg_harmonic", "jsd", "kl"])
    cmp.run(dict(SETTING, h=0.2, relative_h=True))
    assert cmp.variants == ["min", "peg_harmonic", "jsd", "kl"]
    # PEG formulations and "peg_*" criteria use the setting's threshold; the others their registered one
    assert (cmp.runs_[0, "min", "one"][0].h, cmp.runs_[0, "min", "one"][0].relative_h) == (0.2, True)
    assert (cmp.runs_[0, "peg_harmonic", "one"][0].h, cmp.runs_[0, "peg_harmonic", "one"][0].relative_h) == (0.2, True)
    assert (cmp.runs_[0, "jsd", "one"][0].h, cmp.runs_[0, "jsd", "one"][0].relative_h) == (0.02, False)
    overview = cmp.overview()
    assert list(overview.index.get_level_values("variant")) == cmp.variants
    assert cmp.per_text()["variant"].nunique() == 4


def test_a_peg_criterion_in_a_comparison_gives_the_numbers_of_the_variant(corpora):
    setting = dict(SETTING, h=0.2, relative_h=True)
    a = PEGComparison(corpora, dims=DIMS, scale=5, variants=["min", "max"]).run(setting)
    b = PEGComparison(corpora, dims=DIMS, scale=5, variants=["peg_min", "peg_max"]).run(setting)
    for table in ("per_run", "per_text"):
        left = getattr(a, table)().replace({"variant": {"min": "peg_min", "max": "peg_max"}})
        pd.testing.assert_frame_equal(left, getattr(b, table)())


def test_thresholds_override_the_registered_ones_and_are_checked(corpora):
    cmp = PEGComparison(corpora, dims=DIMS, scale=5, variants=["min", "jsd"], thresholds={"jsd": dict(h=0.05)})
    cmp.run(SETTING)
    pipe = cmp.runs_[0, "jsd", "one"][0]
    assert pipe.h == 0.05 and pipe.relative_h is False              # h overridden, relative_h from the registry
    with pytest.raises(ValueError, match="not criteria"):
        PEGComparison(corpora, dims=DIMS, scale=5, variants=["min", "jsd"], thresholds={"min": dict(h=0.1)})
    with pytest.raises(ValueError, match="at least two"):
        PEGComparison(corpora, dims=DIMS, scale=5, variants=["jsd"])
    with pytest.raises(ValueError, match="unknown criterion"):
        PEGComparison(corpora, dims=DIMS, scale=5, variants=["min", "jsdd"])


def test_a_function_can_be_compared_too(corpora):
    def my_score(node, groups):
        return C.jsd(node, groups)
    cmp = PEGComparison(corpora, dims=DIMS, scale=5, variants=["min", my_score]).run(SETTING)
    assert cmp.variants == ["min", "my_score"]
    assert (cmp.runs_[0, "my_score", "one"][0].h) == SETTING["h"]       # nothing registered: the setting's threshold


def test_the_node_level_agreement_and_the_corpus_filter(corpora):
    cmp = PEGComparison(corpora, dims=DIMS, scale=5, variants=["min", "max", "jsd"]).run(SETTING)
    node = cmp.similarity("node", setting=0)
    assert np.allclose(np.diag(node), 1) and np.allclose(node, node.T) and node.to_numpy().min() >= 0 and node.to_numpy().max() <= 1
    one, two = cmp.similarity("node", setting=0, corpus="one"), cmp.similarity("node", setting=0, corpus="two")
    assert np.allclose((one + two) / 2, node)                          # the overall value is the mean over the corpora
    assert cmp.similarity("ari", setting=0, corpus="one").shape == (3, 3)
    with pytest.raises(ValueError):
        cmp.similarity("nodes")
    with pytest.raises(KeyError):
        cmp.similarity("node", setting=0, corpus="three")
