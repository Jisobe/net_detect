# Fault detector comparison

Protocol: episode-aware day-block train/test split; grouped 5-fold CV on train; thresholds from pooled out-of-fold predictions; models fitted on all of train.

Selected: **random_forest** (by mean grouped-CV PR-AUC among GBDT / random forest / MLP).

Always-"no fault" accuracy: 0.9849 on the full dataset, 0.9848 on the test split.

## Test split

| model | accuracy | balanced acc | fault precision | fault recall | fault F1 (95% CI) | PR-AUC (95% CI) | ROC-AUC | episodes flagged | threshold |
|---|---|---|---|---|---|---|---|---|---|
| Always "no fault" | 0.9848 | 0.500 | n/a | 0.000 | 0.000 (0.00–0.00) | 0.015 (0.00–0.03) | 0.500 | 0/14 (0%) | 1.000 |
| Traffic-drop heuristic | 0.9698 | 0.654 | 0.200 | 0.328 | 0.249 (0.00–0.37) | 0.307 (0.01–0.43) | 0.842 | 7/14 (50%) | 0.969 |
| Logistic regression | 0.9890 | 0.671 | 0.846 | 0.344 | 0.489 (0.40–0.59) | 0.467 (0.37–0.59) | 0.939 | 6/14 (43%) | 0.987 |
| GBDT (HistGradientBoosting) | 0.9898 | 0.764 | 0.723 | 0.531 | 0.613 (0.32–0.84) | 0.598 (0.47–0.75) | 0.897 | 10/14 (71%) | 0.806 |
| Random forest (**selected**) | 0.9919 | 0.773 | 0.875 | 0.547 | 0.673 (0.40–0.84) | 0.638 (0.48–0.76) | 0.945 | 9/14 (64%) | 0.255 |
| MLP | 0.9898 | 0.703 | 0.839 | 0.406 | 0.547 (0.47–0.67) | 0.551 (0.41–0.62) | 0.947 | 7/14 (50%) | 0.978 |

## Grouped 5-fold cross-validation (training split, episode-aware day blocks)

| model | PR-AUC (mean ± sd) | ROC-AUC (mean ± sd) | OOF threshold | pooled OOF fault F1 |
|---|---|---|---|---|
| Always "no fault" | 0.015 ± 0.002 | 0.500 ± 0.000 | 1.000 | 0.000 |
| Traffic-drop heuristic | 0.183 ± 0.116 | 0.740 ± 0.059 | 0.969 | 0.220 |
| Logistic regression | 0.341 ± 0.191 | 0.908 ± 0.049 | 0.987 | 0.323 |
| GBDT (HistGradientBoosting) | 0.423 ± 0.113 | 0.911 ± 0.056 | 0.806 | 0.400 |
| Random forest | 0.462 ± 0.149 | 0.938 ± 0.054 | 0.255 | 0.453 |
| MLP | 0.360 ± 0.153 | 0.909 ± 0.051 | 0.978 | 0.367 |

## Split-leakage comparison (same protocol, random row split)

| model | CV PR-AUC grouped → random | test PR-AUC grouped → random | test fault F1 grouped → random | episode recall grouped → random |
|---|---|---|---|---|
| GBDT (HistGradientBoosting) | 0.423 → 0.560 | 0.598 → 0.482 | 0.613 → 0.510 | 71% → 50% |
| Random forest | 0.462 → 0.637 | 0.638 → 0.568 | 0.673 → 0.528 | 64% → 55% |
| MLP | 0.360 → 0.474 | 0.551 → 0.441 | 0.547 → 0.454 | 50% → 45% |

Split sizes: train=21742 rows / 328 faults, test=4200 rows / 64 faults
