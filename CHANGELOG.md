## [0.9.0]

### Added

- **`polartox.criteria`: the split score is pluggable.** A registry of split criteria with one signature,
  `score(node, groups) -> (gain, spread)`: the five PEG formulations (`peg_*`), variance reduction, JSD (= entropy gain),
  Wasserstein, gain ratio (C4.5) and KL from the node, each stored with the threshold used in the paper's comparison.
  `register_criterion`, `get_criterion`, `available_criteria` and `criteria_table` are exported by `polartox`.
- **`criterion=`** on `detect_polarized_subgroups`, `PolarizedTree.build` and `PolarizedTreesPipeline` (a registered name,
  a `Criterion` or a function). `None` (default) is PEG exactly as before; the `peg_*` criteria give the trees of the matching
  `variant`. With `relative_h` the comparison with `h` divides by the criterion's own spread.
- **`PEGComparison`** accepts criteria next to the PEG formulations in `variants`, with `thresholds={name: {h, relative_h}}`
  for the criteria that are not PEG (default: the registered, tuned threshold), a `"node"` measure in `similarity()`
  (agreement of the decisions at the nodes both trees reach) and `corpus=` to restrict `similarity()` to one corpus.

### Changed

- **`criteria_comparison/` moved to `modules/criteria_comparison/`**, next to the other modules, and its notebook is now short: it
  calls `polartox.criteria` and `PEGComparison` instead of carrying its own copies of the criteria and of the tree builder (the
  DICES loading stays in the notebook). It reproduces the saved result files (the same trees, residuals and agreements, to 1e-15).
  `scripts/criteria.sh` runs it.

- **The synthetic hyperparameter search now runs on all ten corpora (A to J)**, not only
  on A, B and C. `BENCHMARK_CORPORA` in `modules/benchmarks/benchmark_config.py` lists all ten, so
  `treesbenchmark.ipynb`, `resultsexploration.ipynb` and `pegcomparison.ipynb` use them
  with no other code change; the same 800 configurations (seed 0) are scored on every
  corpus and ranked by the mean Jaccard over the ten (equal weight per corpus). The
  best configuration is unchanged (`harmonic`, `theta_filter` 0.3, `min_size_frac` 0.02,
  `max_depth` 4, `h` 0.20; mean Jaccard 0.889). The re-scoring in `pegcomparison.ipynb`
  (section 2b) now reproduces the search's own ranking.
- **The five modules moved under `modules/`**: `modules/data_gen/`, `modules/tree_module/`,
  `modules/polarized_trees/`, `modules/peg_comparison/` and `modules/benchmarks/`. The `polartox` package,
  `Dices/`, `tests/` and `scripts/` stay where they were. The links in the READMEs, `PYPI_README.md` and
  `scripts/demos.sh` point to the new paths.
- The saved results in `modules/benchmarks/benchmark_results/` (search, `exploration/`,
  `peg_comparison/`) are regenerated on the ten corpora. `checkpoint/` and
  `synthetic_benchmark_bundle*` are no longer tracked (`.gitignore`): they are
  regenerated, and a stale checkpoint would make a search on other corpora resume from
  the old one.

## [0.8.1]

### Changed

- **Breaking rename: `variant="avg"` → `variant="weighted"`** (PEGavg → PEGweighted). `"avg"` now raises a ValueError that points to `"weighted"`.

### Added

- `PEGComparison` works **without ground truth**. A corpus may be the annotations
  alone, `(annotations, ground_truth)`, or a mix of both (`truth_corpora` lists the
  ones that have it). Without ground truth it analyses the trees themselves:
  - `per_run()`, `overview()` and the new `per_text()`: retention, leaves, depth (the
    deepest leaf, and the mean over leaves), annotators per leaf, residual nDFU
    (unweighted and weighted by annotators), the share of nDFU the splits explained,
    the PEG of all splits and of the first, indeterminate leaves, trees that never
    split, trees that split on two or more dimensions, the dimensions used per tree and
    the dimensions never used;
  - `retention_curve()` (the texts kept for every `theta_filter`),
    `depth_distribution(cumulative=)` and `dimension_usage()` (per dimension: the share
    of trees that split on it, the share whose first split it is, the splits per tree);
  - `similarity(measure, setting)`: how close the trees of two runs are, as a matrix over
    the formulations of a setting or, without `setting`, over every (setting,
    formulation). Measures: `"ari"` and `"nmi"` (the adjusted Rand index and the
    normalized mutual information of the groups the leaves make of the annotators),
    `"dims"` (the dimensions the trees split on) and `"first_split"`.
    `dims_agreement()` and `first_split_agreement()` are shortcuts;
  - `fcp()` (the F, C and P tables of a run), `fcp_comparison()` (F, C or P of all the
    formulations side by side) and `subgroup_overlap()` (do they find the same
    subgroups?);
  - `disagreement()`, `text_summary()` and `show_text()` work without ground truth.
- `polartox.normalized_mutual_information` (the same definition as scikit-learn's, without
  depending on it) and `polartox.tree_statistics(pipeline)` (the structure of the trees a
  pipeline has built, with no ground truth needed).
- `benchmarks/notebooks/resultsexploration.ipynb`: the exploration of the benchmark
  results (the top 20 with every metric and per corpus, the effect of each
  hyperparameter, a controlled `relative_h` experiment, recovery by corpus and by k), and
  `benchmark_config.load_benchmark_dataset()`. The workflow is four notebooks: dataset,
  benchmark, results exploration, PEG comparison.
- New tests for the analysis without ground truth, the similarity measures (the NMI is
  checked against scikit-learn) and the side-by-side F, C and P.

### Changed

- **`PEGComparison` no longer requires ground truth** (0.8.0 raised `TypeError` for
  annotations without it). `recovery_by_k()`, `ari_by_k()` and `check_against_benchmark()`
  need it and raise `RuntimeError` when no corpus has it.
- `per_run()` and `overview()` have more columns (see above). `overview(corpora=None)`
  averages over the corpora (all, or the ones you name), sums the numbers of texts, and
  averages the recovery columns over the corpora that have ground truth.
- `ari_matrix()` is now a shortcut for `similarity("ari", setting)` (same values).
- `save()` writes more: the per-text table, the retention curve, per setting the dimension
  usage, the depth distribution and the similarity matrices (ARI, NMI, dimensions, first
  split), and the F, C and P tables of every run in `fcp/`.
- `run()` raises a `ValueError` that names the setting and the corpus when a
  `theta_filter` keeps no text.
- `benchmarks/`: `treesbenchmark.ipynb` only runs and saves the search,
  `pegcomparison.ipynb` only compares the formulations, and the inspection of the results
  moved to `resultsexploration.ipynb` (which writes `top20_formulations.csv`, into
  `benchmark_results/exploration/`).
- The DICES notebook (`Dices/`) is rebuilt on `PEGComparison`: one configuration of the
  synthetic benchmark, run once per PEG formulation with everything else fixed, then the
  formulations compared (the shape of the trees, ARI, NMI, dimensions and first split
  between them, F, C and P side by side), an example text that every formulation splits
  more than once with the tree of each, and the results and figures saved. The qualitative
  analysis is removed. It needs polartox >= 0.8.1.

### Fixed

- The DICES notebook no longer sets `variant="beta"` (which the package rejects since
  0.8.0) and no longer force-reinstalls polartox from PyPI in its first cell, which
  replaced an editable install.

## [0.8.0]

### Added

- `polartox.peg_comparison` (`PEGComparison`): compares the PEG formulations on the
  same corpora with everything else fixed. `run(settings)` takes the non-PEG
  settings as a dict, a list of dicts or a DataFrame such as
  `PolarizedTreesBenchmark.top_configs_`; `overview()`, `recovery_by_k()`,
  `ari_matrix()`, `ari_by_k()`, `disagreement()`, `text_summary()`,
  `show_text()` and `save()` report on the runs;
  `PEGComparison.from_benchmark(benchmark)` takes the corpora, `dims` and `scale`
  of a benchmark and `check_against_benchmark(table)` checks that a chosen
  row reproduces the numbers the benchmark saved. Ground truth is required,
  as for the benchmark. A runnable demo and a README are in `peg_comparison/`,
  and `benchmarks/notebooks/pegcomparison.ipynb` now uses it.
- `polartox.benchmark.normalize_ground_truth` and `as_text_id`: the validation of
  the ground truth against the annotations that the benchmark did internally,
  now shared with `PEGComparison`.
- `variant="min"` (PEGmin): PEG measured against the *least* polarized
  subgroup, `|nDFU(node) - min_v nDFU(v)|`. Accepted by `compute_peg`,
  `detect_polarized_subgroups`, `PolarizedTree.build` and the pipeline.
- `variant="mean"` (PEGmean): the arithmetic mean of PEGmax, PEGavg and
  PEGmin.
- `variant="harmonic"`: the harmonic mean of PEGmax, PEGavg and PEGmin (0 if
  any of the three is 0). `beta` weights avg against max and min with
  weights (1, beta^2, 1), so the default `beta=1` is the plain harmonic mean;
  the other variants ignore `beta`.
- Comparing trees: `PolarizedTree.leaf_labels(dataset)` (the leaf each annotator
  of the text ends up in), `adjusted_rand_index(labels_a, labels_b)` (the adjusted
  Rand index of two partitions, the same definition as scikit-learn's, without
  depending on it) and `pairwise_ari(pipelines, dataset)` (the mean ARI between
  the trees of different pipelines over the texts they all analysed, e.g. the
  same settings with different PEG formulations). `adjusted_rand_index` and
  `pairwise_ari` live in `polartox.peg_comparison` (exported from `polartox`).
- `check_variant` and `PEG_VARIANTS` in `polartox.polarized_tree`. An unknown
  variant now raises `ValueError` at construction of `PolarizedTreesPipeline`
  and at the start of `detect_polarized_subgroups` (before, only at the first
  split), and `PolarizedTreesBenchmark.run()` builds every pipeline before
  evaluating any, so a bad setting fails at the start of a long search.

### Changed

- **Breaking rename: PRG → PEG.** All PRG names are now PEG:
  `compute_prg` → `compute_peg`, `PolarizedTreesPipeline.subgroup_prg` →
  `subgroup_peg`, the node key `"prg"` → `"peg"`, and the output columns
  `mean_prg` → `mean_peg` and `mean_top_split_prg` → `mean_top_split_peg`.
- **Breaking rename: `variant="var"` → `variant="avg"`** (PRGvar → PEGavg,
  the size-weighted average over subgroups). `"var"` now raises `ValueError`.
- **Breaking: `variant="beta"` is replaced by `variant="harmonic"`.** The old
  PEGbeta was the (beta-weighted) harmonic mean of PEGmax and PEGavg only; it
  no longer exists, and `variant="beta"` raises `ValueError` naming the
  replacement. Results saved with the old `beta` variant used a different
  formula. The default `variant` of `compute_peg`, `detect_polarized_subgroups`,
  `PolarizedTree.build` and `PolarizedTreesPipeline` is now `"harmonic"`.
- `DEFAULT_SEARCH_SPACE` now searches the five formulations `max`, `avg`,
  `min`, `mean` and `harmonic`: 648 settings x 5 = **3,240 valid
  configurations**. `beta` is no longer generated from `variant`; it appears
  in the results only if it is part of the search space. Configurations are
  now enumerated in search-space key order, so a `random` search with a given
  seed samples different configurations than before.
- **Breaking: `polartox.pipeline` now exports only `PolarizedTreesPipeline`.**
  The tree helpers it used to re-export (`compute_peg`, `print_histogram`,
  `detect_polarized_subgroups`, `render_tree_text`) are imported from
  `polartox.polarized_tree`; the top-level `polartox` imports are unchanged.
- `PolarizedTreesBenchmark`: a non-dict entry in an explicit configuration list
  now raises `TypeError: Configuration i must be a dictionary` at construction
  (before, a bare `'int' object is not iterable`).
- `polartox.datagen`: the fixed spread range of the `k=0` negative control is the
  named constant `CONTROL_SPREAD_RANGE` (values unchanged, generated data
  identical); the module's demo is the function `_demo`.

### Fixed

- A pipeline built with `min_size_frac_schedule` can be pickled (it held a
  lambda before), so it works with `PolarizedTreesBenchmark(n_jobs > 1)`. The
  schedule is kept as `pipeline.min_size_frac_schedule`.
- `PolarizedTreesBenchmark` no longer refuses to rebuild a pipeline whose
  constructor takes a required parameter that is not stored as an attribute,
  when the search configuration supplies that parameter.
- Documentation: the data-generator README no longer passes the removed
  `alpha_window` argument (removed in 0.3.1), and the PEG name is
  "Polarization Explanation Gain" throughout.

### Tests and CI

- New regression suite: a golden snapshot of the real pipeline and benchmark
  (`tests/golden_snapshot.json`, skipped when the recorded `ndfu`, numpy,
  pandas and scikit-learn versions differ; `POLARTOX_REQUIRE_GOLDEN=1` makes
  that a failure), hand-computed tests for the five PEG formulations,
  edge-case tests (stopping rules, empty summaries, benchmark validation and
  checkpoints), and a size-weighting test with unequal subgroups.
- CI: an additional job pinned to the golden file's library versions on
  Python 3.12 with `POLARTOX_REQUIRE_GOLDEN=1`, next to the existing
  Python 3.9 to 3.12 matrix.

## [0.6.1] — 2026-09-21

### Added

- `PolarizedTreesBenchmark`: per-corpus evaluation. The new `text_groups`
  argument maps each text to a corpus; recovery metrics are then computed
  per corpus and averaged over corpora (equal weight per corpus).
- `PolarizedTreesBenchmark`: distribution statistics (`median`, `std`,
  `q1`, `q3`, `min`, `max`) next to the mean for `jaccard`, `precision`
  and `recall` (`exact_match` stays a mean, as it is 0/1). The results table
  gains the corresponding `<metric>_<stat>` columns; existing columns keep
  their meaning.
- New benchmark accessors and savers: `get_group_results()` (one row per
  configuration and corpus), `get_text_results()` (raw per-text recovery
  values, e.g. for boxplots), `save_group_results()` and
  `save_text_results()`. The `keep_text_results` argument turns per-text
  storage off.
- Benchmark checkpointing: with `checkpoint_dir` set, `run()` saves its
  progress every `checkpoint_every` configurations (default 50) and resumes
  from the last checkpoint when re-run, so a crash no longer loses the
  search. A checkpoint from a different search (other configurations) is
  ignored. A readable `benchmark_partial_summary.csv` is written next to it.
- Benchmark parallelism: `n_jobs` evaluates configurations in worker
  processes (`-1` = all CPUs; default `1`). Results are identical to a serial
  run and keep configuration order. Each worker holds its own copy of the
  annotations, so memory grows with `n_jobs`.
- Tests for checkpoint/resume, parallel-vs-serial equivalence and `n_jobs`
  validation.

### Changed

- Polarized tree construction is roughly 7–9× faster: nodes are handled as
  index arrays with per-group rating histograms and a cached nDFU, instead
  of a pandas `groupby` per dimension per node. Output is unchanged — trees
  (structure, values and value types) were verified identical to the
  previous implementation, including with missing values in dimension
  columns. A full 800-configuration benchmark drops from hours to minutes.
- `treesbenchmark.ipynb` uses per-corpus evaluation, checkpointing and
  `n_jobs`, and saves the extra outputs (`benchmark_text_results.csv`,
  `benchmark_report.json`, `top_configurations.csv`,
  `fcp_inference_diagnostics.json`).

## [0.6.0] — 2026-09-04

### Changed (breaking)

- Split `polartox.polarized_trees` into two modules along a tree/pipeline
  boundary: `polartox.polarized_tree` (single-tree construction and
  inspection: `PolarizedTree`, `detect_polarized_subgroups`, `ndfu_score`,
  `compute_prg`, `render_tree_text`, `jaccard`) and `polartox.pipeline`
  (corpus-level orchestration: `PolarizedTreesPipeline`). The old
  `polartox.polarized_trees` module no longer exists — update
  `from polartox.polarized_trees import ...` to `from polartox.polarized_tree
  import ...` or `from polartox.pipeline import ...` as appropriate.
- `PolarizedTreesPipeline.trees_` now holds `PolarizedTree` instances
  instead of raw `(leaves, root)` tuples. Code that unpacked
  `leaves, root = pipeline.trees_[text_id]` directly must switch to
  `tree.get_leaves()` / `tree.get_root()`.
- `PolarizedTreesPipeline.inspect_tree(...)` is **removed**. Index into
  `pipeline.trees_[text_id]` to get the `PolarizedTree` directly and call
  `tree.inspect(dataset, show_distributions=...)` on it — the whole point
  of `trees_` holding real `PolarizedTree` objects now is that callers use
  the tree's own API instead of going through the pipeline.

### Added

- `PolarizedTree`: a new public class wrapping one text's built tree.
  Exposes `get_root()`, `get_leaves()`, `n_leaves`, `depth`,
  `internal_nodes()`, `find_node(path)`, `node_ratings(dataset, path)`,
  `node_distribution(dataset, path)`, `leaf_distributions(dataset)`,
  `render()`, and `inspect(dataset, show_distributions=False)`. Can be
  built and used directly on a single text's ratings, independent of
  `PolarizedTreesPipeline` or a corpus.
- `polarized_tree/` folder: new README and `polarized_tree_demo.ipynb`
  demonstrating `PolarizedTree` standalone (build one tree, render it,
  inspect distributions, walk/query it programmatically) without going
  through the pipeline.

### Documentation

- Top-level `README.md` and `PYPI_README.md` now link every notebook in
  the repository: the end-to-end DICES workflow
  (`Dices/DICES_polarized_trees_end_to_end.ipynb`) and all five
  component demos (`data_gen/datagen_demo.ipynb`,
  `polarized_tree/polarized_tree_demo.ipynb`,
  `polarized_trees/trees_demo.ipynb`,
  `benchmarks/notebooks/datasetdemo.ipynb`,
  `benchmarks/notebooks/treesbenchmark.ipynb`) — previously only
  `treesbenchmark.ipynb` was mentioned, and only by name, with no link.
- Updated `README.md`, `PYPI_README.md`, `polarized_trees/README.md`,
  `data_gen/README.md`, and `polartox/datagen.py` docstrings to reflect
  the `polartox.polarized_tree` / `polartox.pipeline` module split.
- Moved the DICES end-to-end notebook, its diagnostics CSVs, and the
  example tree image out of `polarized_trees/` into a new top-level
  `Dices/` folder, with its own README, since it is real-data inference
  rather than a synthetic `PolarizedTreesPipeline` demo like the rest of
  `polarized_trees/`.
- Added `polarized_tree/README.md` documenting the `PolarizedTree` API.

### Testing

- Added 16 dedicated `PolarizedTree` tests covering every public method:
  `build()` (verified to match `detect_polarized_subgroups()` exactly),
  `get_root()`/`get_leaves()`, `n_leaves`/`depth` (including a
  never-splits tree, to guard the empty-`max()` edge case), `internal_nodes()`,
  `find_node()` (root, every leaf's own path, and an invalid path),
  `node_ratings()` (including that it isolates its own `text_id` out of a
  multi-text dataset rather than leaking other texts' rows),
  `node_distribution()`/`leaf_distributions()`, `render()`, and `inspect()`
  with and without `show_distributions`. Previously `PolarizedTree` had no
  direct tests — only incidental coverage through `PolarizedTreesPipeline`.
- Verified end-to-end: full test suite (104/104), a built sdist and wheel
  each installed and smoke-tested in isolated virtual environments, and
  `twine check` on both artifacts.

## [0.5.0] — 2026-08-17

### Added

- Added `PolarizedTreesBenchmark` for systematic hyperparameter search and
  model selection using annotation data with known ground truth.
- Added support for both `full` and `random` configuration search, including
  reproducible random sampling through a user-specified seed.
- Added configurable recovery metrics, selection metric, and selection
  direction for flexible model selection.
- Added support for custom search spaces as well as explicit lists of
  configurations.
- Added the paper's default benchmark search space of **3,240 valid
  configurations**, including conditional beta values for the `max`, `var`,
  and `beta` variants.
- Added benchmark outputs for complete configuration results, ranked
  configurations, best configuration, best score, best pipeline, and
  benchmark reports.
- Added comprehensive benchmark tests covering input validation,
  configuration generation, search strategies, model selection, ranking,
  reporting, saving, and the end-to-end workflow.

### Changed

- Updated the benchmark implementation to distinguish between ordinary
  Cartesian-product search spaces and the conditional `variant`/`beta`
  configuration space used in the paper.
- Updated the benchmark defaults to reproduce the paper's configuration
  search.
- Updated the benchmark workflow to support both the research benchmark and
  general-purpose user-defined benchmarks.
- Updated the benchmark notebook to use the package `PolarizedTreesBenchmark`
  implementation rather than manual hyperparameter selection.
- Updated the benchmark reproducibility documentation to describe the full
  benchmark workflow, configurable settings, model selection, and subsequent
  ground-truth-free inference.
- Updated the benchmark README with a methodological overview figure and
  clearer documentation of the synthetic benchmark and inference workflow.

### Testing

- Added tests verifying that the default paper search space produces exactly
  **3,240 valid configurations**.
- Added tests verifying the conditional beta values:
  `max → 1.0`, `var → 1.0`, and
  `beta → {0.5, 1.0, 2.0}`.
- Added tests ensuring custom small search spaces and explicit configuration
  lists remain supported.
- Added tests for reproducibility of random configuration sampling.
- Verified the benchmark test suite passes successfully.

## [0.4.0] — 2026-08-16

### Changed

- Reorganized the repository into a clearer separation between the
  installable `polartox` package, benchmark code, documentation, and
  reproducibility materials.
- Revised the project documentation and examples to provide a more direct
  introduction to synthetic data generation and Polarized Trees usage.
- Updated the benchmark workflow to use fixed synthetic corpora for
  hyperparameter selection and a separate unseen synthetic corpus for final
  inference, matching the experimental procedure described in the revised
  paper.
- Updated the benchmark documentation to report the explored
  hyperparameter configurations, selected configuration, recovery results,
  and inference diagnostics separately from the package documentation.
- Revised the paper to reflect the final Polarized Trees methodology,
  synthetic evaluation environment, model-selection procedure, and
  inference evaluation.
- Updated the repository notebooks and supporting documentation to match the
  revised paper and the current package structure.

### Documentation

- Added clearer package-level documentation for `polartox.datagen` and
  `polartox.polarized_trees`.
- Added guided demos for synthetic data generation and Polarized Trees.
- Added a dedicated benchmark README documenting the reproducibility
  workflow and experimental results.


## [0.3.2] — 2026-07-06

### Reverted
- `AnnotatorPool.alpha_window` (added in 0.3.0) is **removed**. Narrowing
  co-active dimensions' alpha values together improved recovery metrics,
  but only by making the synthetic data easier to solve, not by improving
  the detection algorithm. If real annotator disagreement has one dominant
  demographic driver and a much weaker secondary one on the same text —
  entirely plausible — the generator should be able to produce that case,
  not quietly exclude it. `_sample_text_config` reverts to fully
  independent per-dimension alpha draws.
- The `intensity_range=(0.6, 1.0)` recommendation from 0.3.0 is likewise
  withdrawn; `DEFAULT_INTENSITY_RANGE=(0.3, 1.0)` remains the reference
  configuration.

### Added
- `polarized_trees.PolarizedTreesPipeline`: new `relative_h` parameter
  (default `False`). When `True`, the splitting-gain threshold `h` is
  compared against `PRG / node's own nDFU` (a fraction of remaining
  disagreement explained) instead of the raw PRG value. Fixes the same
  "absorption" problem `alpha_window` was targeting, but at the actual
  source: the paper's fixed-threshold `h` unfairly penalizes a real-but-
  weaker cause in an already-mostly-resolved subgroup, since the same raw
  PRG value means a small fraction of a large residual or a large fraction
  of a small one, and the original comparison couldn't tell those apart.

### Corpus-level impact (3-dataset baseline, unmodified generator, tree fix only)
| Dataset | Jaccard (v1, absolute h=0.05) | Jaccard (v2, relative h=0.15) |
|---|---|---|
| A — default | 0.812 | 0.863 |
| B — weak signal | 0.846 | 0.882 |
| C — deep (k=3,4 biased) | 0.820 | 0.825 |

Every metric (jaccard, precision, recall, exact match) improved or stayed
flat across all three corpora with `relative_h=True` — no regressions
observed anywhere, unlike every `min_size`-based fix attempted previously,
each of which improved one case only by taking an equal amount away from
another. `relative_h=True, h=0.15` is now the recommended configuration.

### Why this approach over 0.3.0's `alpha_window`
`alpha_window` changed *what the generator is allowed to produce*.
`relative_h` changes *how the tree judges a split* — a fix to the
detection algorithm itself, testable and shown to generalize on the
original, unmodified, harder synthetic data. This is the more honest fix:
if the method's F/C/P output is to be trusted on real data (where there's
no control over how mismatched true causes' strengths are), the
improvement needs to live in the algorithm, not in how forgiving the test
data is.

---

## [0.3.0] — 2026-07-06
**⚠️ Superseded by 0.3.1.** The `alpha_window` parameter and
`intensity_range=(0.6, 1.0)` recommendation below were reconsidered and
reverted — see 0.3.1 for why and what replaced them. Left here for
history.

### Changed
- `AnnotatorPool`: added `alpha_window` parameter (default `0.15`). For
  texts with 2+ active dimensions, alpha is now drawn from a shared
  per-text base value +/- `alpha_window`, instead of fully independent
  draws per dimension. **This changes generated data for the same seed.**
  Fixes an "absorption" failure mode where independent draws could pair
  a strong dimension with a much weaker co-active one; the tree would
  then reliably find only the strong dimension, missing the other
  entirely. Measured on 200 k=2 texts: reduced from 63% to 38% of texts
  showing this exact pattern. Not eliminated -- documented as a known,
  reduced-but-present limitation.

### Recommended defaults updated
- `intensity_range=(0.6, 1.0)` (previously `(0.3, 1.0)`) is now the
  suggested default when validating `polarized_trees`, based on direct
  testing showing it improves recovery at k=3 (jaccard 0.854→0.954) and
  k=4 (0.850→0.897) with no measurable cost elsewhere. `DEFAULT_INTENSITY_RANGE`
  itself is unchanged to avoid a silent behavior change for existing code
  relying on the old default; pass `intensity_range=(0.6, 1.0)` explicitly.

### Corpus-level impact (200-text synthetic validation, both changes combined)
| | Before | After |
|---|---|---|
| Overall jaccard | 0.811 | 0.871 |
| Overall exact match | 0.595 | 0.686 |
| k=2 jaccard | 0.612 | 0.675 |
| k=3 jaccard | 0.854 | 0.954 |
| k=4 jaccard | 0.850 | 0.897 |

## [0.2.0] — 2026-07-06

### Added
- `polartox.polarized_trees`: Polarized Trees detection algorithm (paper
  Steps 1–6), built on the collaborative `ndfu` package. `PolarizedTreesPipeline`
  covers the full pipeline: nDFU-based text filtering, per-text tree
  construction, pole assignment, and corpus-level metrics (Dimension
  Frequency, Subgroup Pole Consistency, Subgroup PRG).
- `diagnostics()`: ground-truth-free corpus statistics (retention rate,
  mean residual nDFU, indeterminate rate, etc.) — usable on real annotation
  data with no known answer to check against.
- `recovery_metrics()`: jaccard/precision/recall/exact-match against known
  ground truth — a validation harness for synthetic data only, kept
  separate from the ground-truth-free metrics above.
- `inspect_tree()`: per-text drill-down with an optional rating-distribution
  histogram at every node.
- `run_full_evaluation()`: single entry point running the whole pipeline;
  returns F/C/P and diagnostics always, plus recovery metrics and
  validation-enriched F/C/P columns (`ever_truly_active`,
  `true_lean_match_rate`, `mean_true_alpha`) when `ground_truth` is supplied.

### Design decisions (empirically validated departures from the paper)
- `min_size_frac` (default 3% of each text's annotator count) replaces a
  fixed `min_size`. The paper's `nmin=2` is a mathematical floor, not a
  reliability threshold: tested directly, `min_size=2` produced a coin-flip
  ("indeterminate") leaf in 100% of texts and 76% larger trees on average,
  versus 8.9% and a meaningfully lower jaccard-vs-ground-truth gap at
  `min_size=50` on the same corpus. A fixed count doesn't generalize across
  datasets with different annotator densities, hence the fraction-based default.
- `variant="beta"` (PRGbeta, harmonic mean of PRGmax and PRGvar) replaces
  the paper's stated primary criterion, PRGmax alone. Found a concrete case
  where PRGmax picked a spurious dimension over a real one because its
  worst-case-only design penalizes a mostly-good split for one bad subgroup;
  PRGbeta corrected this while avoiding PRGvar's tendency to produce values
  too small to clear a sensible `h`.
- `theta_stop`: a node-level pre-filter with no equivalent in the paper's
  pseudocode. Stops a node immediately if its own nDFU is already low,
  without searching for a split. Removing it on one test text increased
  the tree from 6 to 58 leaves, fragmenting on dimensions with no real
  effect on that text.

---

## [0.1.1] — 2026-07-04

### Fixed
- `GeneratedDataset.describe_text()` no longer leaks numpy string reprs (`np.str_(...)`) into printed dimension names; `ground_truth`'s `active_dims` now stores plain Python `str` instead of numpy string objects.
- `describe_text()` now explains what `alpha` means inline (`intensity: 0 = no effect, 1 = fully deterministic pole`) and formats lean/rating-count output more readably.
- `GeneratedDataset.text_ids_by_k()` now prints a truncated, readable summary (count + first N ids) instead of dumping the full list, while still returning the complete list for programmatic use.

---

## [0.1.0] — 2026-07-04

### Changed
- Full rewrite and rename from `toxpol-nlp`. This is a new baseline, not a
  continuation of `toxpol-nlp`'s version history.
- Synthetic data generation mechanism replaced entirely: severity tiers
  (High/Moderate/Low) and geometric-mean-of-weights + median threshold are
  replaced by a k-active-dimensions design, where each active dimension's
  pull is governed by a single continuous intensity parameter (`alpha`),
  and identities' rating distributions are the elementwise product of their
  active-dimension shapes.
- `bias_configs` renamed to `ground_truth`; structure changed accordingly
  (see `data_gen/README.md` migration notes).
- `generate_dataset` now returns a `GeneratedDataset` object (still unpacks
  as `(dataset, ground_truth)` for backward compatibility), adding
  `.head()`, `.tail()`, `.sample()`, `.describe_text()`, and
  `.text_ids_by_k()`.
- nDFU is no longer reimplemented in this package. `polartox` depends on
  the collaborative [`ndfu`](https://github.com/ipavlopoulos/ndfu) package
  (Pavlopoulos & Likas, 2024) directly, installable via the `[ndfu]` extra.

### Removed
- `pool.describe_bias`, `pool.analyze`, `pool.summarize`, `pool.summarize_all`.
- `toxic_range` / `civil_range` / `neutral_range` / `exclude` /
  `high_ratio` / `moderate_ratio` / `low_ratio` / `low_unimodal_share`
  parameters.

### Why
The previous weight-averaging mechanism capped achievable nDFU well below 1
— a Central Limit Theorem artifact of averaging many annotators sampled
from a large pool. The new multiplicative mechanism composes signal
instead of diluting it, reaching the full nDFU range.

---

## Prior history (`toxpol-nlp`, deprecated)
See the [`toxpol-nlp` PyPI page](https://pypi.org/project/toxpol-nlp/) for
changelog entries prior to this rewrite.