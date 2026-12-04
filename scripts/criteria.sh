#!/usr/bin/env bash
# The split-criteria comparison on DICES: PEG against five established criteria, in the same tree.
# Needs datasets/dices_350.csv and datasets/dices_990.csv. About 20 s.
source "$(dirname "$0")/_common.sh"
run_nb modules/criteria_comparison/criteria_comparison.ipynb
