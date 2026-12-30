# Baseline comparison: AU and apunim against Polyphony Trees

Both baselines try to explain polarization through annotator groups. We run them on the same 133 polarized DICES
texts (28 in DICES-350, 105 in DICES-990), with the same preprocessing, polarization threshold (nDFU >= 0.30) and
minimum group size as the trees, and compare what they can and cannot say. `polartox/` and `modules/` are not touched.

| folder | framework | script | outputs |
|---|---|---|---|
| `au/` | A Posteriori Unimodality (Pavlopoulos & Likas 2024) | `run_au.py` | `au_results.txt`, `au_per_text.csv`, `au_per_text_dimension.csv` |
| `apunim/` | apunim (Tsirmpas & Pavlopoulos 2026), official package | `export_data.py`, `run_apunim_official.py`, `compare_official.py` | `apunim_official.csv`, `apunim_official_comparison.txt`, `tree_usage.csv` |

Shared helpers: `common.py`. AU: `python au/run_au.py` (our own code; see the note in the AU section). apunim: see below.

**apunim: official library only.** The apunim numbers below come from the official package (`apunim` 1.0.6, installed with
`pip` in `.venv312`, Python 3.12) and nothing else. `apunim/run_apunim.py` is an earlier reimplementation of ours that
is replaced by the library run and is not used for any number here. The library defines apunim = (E - O)/(1 - E),
positive when a group is calmer than random groups of its size, i.e. when polarization is attributed to the group.

## AU

AU says a polarized text is explained by a dimension when every group of that dimension is unimodal (nDFU = 0).
It is yes/no, per text and per dimension, with no tolerance.

- It explains **0 of 133 texts** on DICES, strictly (nDFU = 0), with a tolerance of 0.10 (the trees' stop value),
  with or without the minimum group size.
- Reason: in every text and for every dimension, some group stays polarized. Over the 133 texts, the lowest over
  dimensions of the highest group nDFU has median 0.50 (quartiles 0.40 and 0.62, minimum 0.31). AU fires on 24% of the
  texts only if "unimodal" is relaxed to nDFU < 0.40, on 47% below 0.50 and on 72% below 0.60, which is no longer
  unimodal.
- The trees, on the same texts, split 133, 132, 122, 46 and 85 of them (PEGmin, PEGmean, PEGmax, PEGwavg, PEGharm),
  with several dimensions in most.

Where AU lacks: it is a one-dimension yes/no test, it gives no group, no pole and no amount, and on texts where
disagreement comes from several dimensions together it cannot fire at all. Where the trees are better: they return the
groups, their opinions and the explained share. Where the trees lack: AU needs no tuning and has a clear definition of
"explained", while the trees' result depends on h, the minimum group size and the formulation.

## apunim (official library)

Run with `.venv312/Scripts/python.exe apunim/run_apunim_official.py` (settings: `num_bins=3`, `iterations=100`,
`alpha=0.05` with Benjamini-Hochberg correction across the groups of one call, `seed=0`, two-sided). Two runs per
dataset and dimension: on the 133 polarized texts, and on all texts with the library's own filter. The library works at dataset level: for each
group of one dimension it asks whether the group is more or less polarized than random groups of its size, over the
texts. Output: `apunim/apunim_official.csv`; comparison with the trees: `apunim/apunim_official_comparison.txt`
(`compare_official.py`).

On the 133 polarized texts (library values):

- **Few groups are significant.** DICES-350: 4 of 11 groups (2 positive, 2 negative). DICES-990: 7 of 11 (4 positive,
  3 negative). Gender is significant in neither dataset.
- **Race is the strongest dimension in both.** Mean |apunim| over its groups is 0.175 (DICES-350) and 0.212
  (DICES-990), against 0.03 for gender. Largest positive values: Black 0.23 and White 0.21 in DICES-350;
  Hispanic/Latino 0.31 and White 0.17 in DICES-990.
- **The sign of a group is not stable between the datasets.** The same group has the same sign in 7 of 11 cases.
  Black is +0.23 in DICES-350 and -0.21 in DICES-990, Hispanic/Latino -0.17 and +0.31, Gen X+ -0.20 and +0.09,
  Gen Z +0.10 and -0.09.
- **Agreement with the trees is partial.** The trees agree on race (first split of PEGharm in 54% and 44% of the
  texts, the largest of the four dimensions). Gender is near zero in apunim but PEGharm splits on it in 57% and 53% of
  the texts (almost never first). The rank correlation between a group's apunim and the number of trees with the
  group on a path is between -0.13 and +0.23 over 11 groups (not significant; undefined for PEGmin and PEGmean in
  DICES-350, where every group appears in all trees).
- **On all texts** (library filter, not our threshold) the values are smaller, for example race: Black +0.05 and
  Asian -0.06 in DICES-350, Hispanic/Latino +0.12 and Black -0.14 in DICES-990, and 7 of 11 groups are significant
  in both datasets.

Where apunim lacks: no text-level view, one dimension at a time, no combinations, no opinion or pole of a group, and
the sign of a group changes between datasets. Where the trees lack: no significance test, and the shuffled-annotator
control shows that explained share alone is not enough (shuffled trees still reach 17.0% against 17.7%). apunim
attaches a null model and a corrected p-value to every group, and by design it works with few annotations per text,
where a tree needs many (not tested here).

## What this does not show

- The two frameworks answer different questions (dimension or group at dataset level versus the groups and opinions of
  one text), so there is no single score to rank them. Only the numbers above are measured here.
- The Spearman correlations over 11 groups are exploratory.
- No experiment here uses few annotations per text, where apunim is designed to work and the trees are not.
