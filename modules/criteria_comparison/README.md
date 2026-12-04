# Split-criteria comparison on DICES (informal experiment)

Does the split criterion change how much polarization a Polarized-Trees-style tree explains on real data? The notebook plugs **ten
criteria** into one tree, so only the split score changes, and compares them on DICES-350 and DICES-990. The criteria are
`polartox.criteria`, the trees and the comparison are `PolarizedTree` / `PEGComparison` (with `criterion=` and `variants=`), so the
notebook only loads DICES, lists what to compare and writes the results. The synthetic corpora are **not** used here; they only gave the
thresholds (below).

## Contents

| File | What it is |
|---|---|
| `criteria_comparison.ipynb` | the notebook, saved with its outputs |
| `results/dices_results.csv` | residual nDFU in the leaves on DICES-350, DICES-990 and their mean |
| `results/dices_efficiency.csv` | explained (share), splits and efficiency on the same three groups |
| `results/ari_results.csv` | agreement between the trees of every pair of criteria on DICES |
| `results/synthetic_results.csv` | **left over** from an earlier version of the notebook; it is not produced any more |

## The ten criteria

The five PEG formulations of `polartox` (harmonic, weighted, max, min, mean), variance reduction, JSD (size-weighted generalised
Jensen-Shannon divergence, which equals the entropy information gain), Wasserstein, gain ratio (C4.5) and KL from the node (add-one
smoothed). Each is a function `score(node, groups)` of the rating histogram of a node and of the subgroups a split would create,
registered in `polartox.criteria` (`criteria_table()` lists them with their thresholds). To compare others, edit `CRITERIA` in the first
code cell: any registered name, a PEG formulation (`"min"`, ...) or your own function (`polartox.register_criterion`).

## Setup

- **Tree:** `polartox.polarized_tree.detect_polarized_subgroups` itself, with its `criterion=` argument.
- **Shared hyperparameters** (chosen on the synthetic corpora, Section 5 of the paper): `theta_filter` 0.30, `min_size_frac` 0.02,
  `max_depth` 4, `theta_stop` 0.10.
- **Threshold h.** The five PEG formulations are all built from nDFU, so they share the selected value: **h = 0.20, relative** (the gain
  divided by the node's own spread). The other criteria measure variance or entropy, which are on other scales: with PEG's value they
  almost never split on DICES (one leaf per tree), so each has its own threshold, tuned on the synthetic corpora A to J by the same
  measure as in Section 5 (recovery of the planted dimensions). Thresholds: PEG harmonic relative 0.20; PEG weighted relative 0.20; PEG max relative 0.20; PEG min relative 0.20; PEG mean relative 0.20; Variance reduction relative 0.05; JSD (= entropy gain) absolute 0.02; Wasserstein relative 0.30; Gain ratio (C4.5) absolute 0.02; KL from node absolute 0.02.
- **DICES:** the same preprocessing as `Dices/DICES_polarized_trees_end_to_end.ipynb`. Polarised items (nDFU >= 0.30): 28 in DICES-350,
  105 in DICES-990. **Tree sizes are not matched.**
- **Measures per item:** initial nDFU at the root; residual nDFU (annotator-weighted mean over the leaves); **explained = (initial -
  residual) / initial**, the share of the item's polarization the splits remove (as in Table 2 of the paper); splits = internal nodes;
  efficiency = explained / splits, and 0 when the tree never splits or explained <= 0.
- **Check:** the five PEG rows reproduce Table 2 of the paper (leaves, share explained, share never split) up to rounding.

## Data needed and how to run

`datasets/dices_350.csv` and `datasets/dices_990.csv` (git-ignored; the overall bias question is `Q3_bias_overall` in the 350 file and
`Q3_unfair_bias_overall` in the 990 file). From the repository root, with `polartox` installed:

    python scripts/run_notebook.py modules/criteria_comparison/criteria_comparison.ipynb      # or scripts/criteria.sh

## Results

Residual nDFU, annotator-weighted, lower is better:

| Rank | Criterion | DICES-350 | DICES-990 | Both | Leaves (350 / 990) |
|---|---|---|---|---|---|
| 1 | PEG min | 0.341 | 0.341 | 0.341 | 20.6 / 10.5 |
| 2 | PEG mean | 0.380 | 0.351 | 0.365 | 18.2 / 10.6 |
| 3 | JSD (= entropy gain) | 0.395 | 0.349 | 0.372 | 15.5 / 9.7 |
| 4 | KL from node | 0.406 | 0.343 | 0.374 | 13.2 / 9.8 |
| 5 | Gain ratio (C4.5) | 0.449 | 0.371 | 0.410 | 10.2 / 8.9 |
| 6 | PEG harmonic | 0.444 | 0.406 | 0.425 | 7.5 / 5.3 |
| 7 | Variance reduction | 0.484 | 0.373 | 0.429 | 4.9 / 7.0 |
| 8 | PEG max | 0.432 | 0.426 | 0.429 | 16.9 / 9.1 |
| 9 | PEG weighted | 0.503 | 0.405 | 0.454 | 2.5 / 3.0 |
| 10 | Wasserstein | 0.527 | 0.428 | 0.477 | 3.3 / 4.9 |

Explained, the share of the item's polarization the splits remove, higher is better:

| Rank | Criterion | DICES-350 | DICES-990 | Both | Splits per tree |
|---|---|---|---|---|---|
| 1 | PEG min | 0.375 | 0.240 | 0.307 | 10.13 |
| 2 | PEG mean | 0.321 | 0.221 | 0.271 | 9.10 |
| 3 | JSD (= entropy gain) | 0.292 | 0.224 | 0.258 | 7.66 |
| 4 | KL from node | 0.267 | 0.239 | 0.253 | 6.76 |
| 5 | Gain ratio (C4.5) | 0.213 | 0.188 | 0.200 | 5.52 |
| 6 | PEG max | 0.236 | 0.095 | 0.166 | 8.02 |
| 7 | PEG harmonic | 0.204 | 0.121 | 0.163 | 3.39 |
| 8 | Variance reduction | 0.145 | 0.180 | 0.163 | 3.11 |
| 9 | PEG weighted | 0.102 | 0.117 | 0.110 | 0.96 |
| 10 | Wasserstein | 0.078 | 0.081 | 0.079 | 1.96 |

Efficiency, the share explained per split, higher is better:

| Rank | Criterion | DICES-350 | DICES-990 | Both | Splits per tree |
|---|---|---|---|---|---|
| 1 | PEG weighted | 0.0469 | 0.0529 | 0.0499 | 0.96 |
| 2 | PEG harmonic | 0.0288 | 0.0490 | 0.0389 | 3.39 |
| 3 | KL from node | 0.0259 | 0.0508 | 0.0384 | 6.76 |
| 4 | JSD (= entropy gain) | 0.0268 | 0.0484 | 0.0376 | 7.66 |
| 5 | Variance reduction | 0.0236 | 0.0503 | 0.0369 | 3.11 |
| 6 | PEG min | 0.0270 | 0.0464 | 0.0367 | 10.13 |
| 7 | PEG mean | 0.0266 | 0.0414 | 0.0340 | 9.10 |
| 8 | Gain ratio (C4.5) | 0.0198 | 0.0457 | 0.0328 | 5.52 |
| 9 | Wasserstein | 0.0127 | 0.0343 | 0.0235 | 1.96 |
| 10 | PEG max | 0.0205 | 0.0256 | 0.0231 | 8.02 |

## Limits to keep in mind

- **Tree size.** A bigger tree leaves less polarization and explains more, so residual and explained mostly rank the criteria by tree
  size. Efficiency goes the other way: it rewards criteria that split little, and it is 0 on items that never split (PEG weighted never
  splits on 21 of 28 DICES-350 items and 66 of 105 DICES-990 items). Read all three together with the splits.
- **Thresholds.** Each of the five other criteria has a threshold of its own, tuned on the synthetic corpora (13-setting grid). The five PEG
  formulations share the one selected in Section 5 for PEG harmonic, so four of them were not tuned for themselves.
- **Negative explained.** On some items the leaves are on average more polarised than the root. No annotator drops out of the leaves
  (checked), so this comes from the score: PEG rewards a change in polarization in either direction, and a split can gather the
  disagreement into one more polarised group.
- **Small samples.** DICES-350 has 28 polarised items and DICES-990 has 105; no confidence intervals are reported.
