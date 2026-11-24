# Random Forest Notebook: Cell-by-Cell Guide

This guide walks through `DATA103_Group_2_RandomForest.ipynb` (Section 14). For each cell it says what the cell does and what it produced in the saved run.

**Notation**
- **dev** = 2008–2019 (used for training and cross-validation)
- **test** = 2020–2022 (scored only once, at the end)
- **MAE** = mean absolute error, in cases per week. Lower is better.
- **CV** = 5-fold expanding-window time-series cross-validation on dev

---

## Cell 0 (markdown): Introduction

**What it does:** Explains what a random forest is and why it's worth trying after Poisson regression. A forest can capture thresholds and interactions without a straight-line assumption, and it needs no `log1p` or scaling.

It also states two limitations up front:
- A forest predicts by averaging training weeks, so it can't forecast more cases than it has already seen, and it flattens spikes.
- Feature importance shows what the model *relies on*, not cause and effect.

**Result:** None (text only).

---

## Cell 1 (code): Setup and data split

**What it does:**
- Imports pandas, numpy, matplotlib and scikit-learn (`RandomForestRegressor`, `permutation_importance`, `TimeSeriesSplit`, `ParameterGrid`).
- Sets constants: `SEED = 42`, `N_FOLDS = 5`, target = `case_total` (weekly leptospirosis cases).
- Defines the two candidate **feature sets**. Both share the `COMMON` features (`week_sin`, `week_cos`, `cases_lag1`, `cases_ma4`, `tave_lag1`) and differ only in rainfall:
  - `rain lags 1-4`: rainfall 1, 2, 3 and 4 weeks before (`pr_lag1`–`pr_lag4`)
  - `rain rolling mean`: the 4-week rolling mean of rainfall (`pr_roll4`)
- Loads the shared feature table `iloilo_features.csv` and keeps the 1-week-ahead rows (`horizon == 1`).
- `dev_test()` splits the data into dev and test.

**Result:**
```
dev: 620 weeks (2008-02 to 2019-12), test: 156 weeks (2020-01 to 2022-12)
```

---

## Cell 2 (markdown): Heading 14.0, shared helpers and baselines

**What it does:** Notes that the next cell repeats the helpers and baselines from Sections 11.4 and 12, so this notebook can run on its own.

**Result:** None.

---

## Cell 3 (code): Evaluation helpers and baselines

**What it does:**
- `scores()` returns MAE and RMSE.
- `run_cv()` runs 5-fold `TimeSeriesSplit` on dev. Each fold trains on earlier weeks and is scored on the weeks after them, so the model never sees the future.
- `run_test()` fits on all of dev and scores on test.
- Defines two **baselines** that any real model should beat:
  - **4-week moving average:** predicts the average of the last 4 weeks (`cases_ma4`).
  - **Seasonal naive:** predicts the average count for that week of the year in the training data.
- Runs both baselines through CV and the test set and stores the results for later comparison.

**Result:** No printed output. The results are stored in `baseline_cv` and `baseline_test`.

---

## Cell 4 (markdown): Heading 14.1, tuning

**What it does:** Explains the hyperparameter search. Every combination is scored by mean CV MAE on dev, and the test set is not used. The table of values tried:

| Setting | Values tried | What it controls |
|---|---|---|
| Feature set | 4 rainfall lags / their mean | Same choice as Poisson (Section 13.1) |
| `max_depth` | None, 4, 8 | How deep each tree can split |
| `min_samples_leaf` | 1, 5, 10 | Minimum weeks per leaf (larger = smoother) |
| `max_features` | 0.66, 1.0 | Share of features each split can choose from |
| `criterion` | squared error, Poisson | Poisson deviance suits count data |

It also notes that a wider first search had included `min_samples_leaf = 20` and `max_features = 0.33`. Both were clearly worse (about 4.8 vs. 4.2 CV MAE), so they were dropped to cut run time from about 14 to about 4 minutes. That first search is **not** in the notebook; only this sentence describes it.

**Result:** None.

---

## Cell 5 (code): Grid search

**What it does:**
- `random_forest(features, **params)` builds a fit-and-predict function for a 300-tree forest with `random_state = 42`.
- `ParameterGrid` lists all 3 × 3 × 2 × 2 = 36 hyperparameter combinations. Run for both feature sets, that's **72 forests**, each scored with 5-fold CV.
- The results are sorted by mean CV MAE. The top row is kept as `best_features` and `best_params`.

**Result:**
```
Best: rain rolling mean, {'max_depth': 8, 'min_samples_leaf': 5, 'max_features': 0.66, 'criterion': 'poisson'}
```

Top 10 combinations:

| # | Features | Criterion | max_depth | max_features | min_samples_leaf | CV MAE | CV RMSE |
|---|---|---|---|---|---|---|---|
| 0 | rain rolling mean | poisson | 8 | 0.66 | 5 | **3.962** | 8.637 |
| 1 | rain rolling mean | poisson | 4 | 1.00 | 5 | 3.963 | 8.642 |
| 2 | rain lags 1-4 | poisson | None | 0.66 | 5 | 3.966 | 8.750 |
| 3 | rain lags 1-4 | poisson | 8 | 1.00 | 5 | 3.966 | 8.815 |
| 4 | rain lags 1-4 | poisson | None | 1.00 | 5 | 3.967 | 8.819 |
| 5 | rain rolling mean | poisson | 8 | 1.00 | 5 | 3.968 | 8.672 |
| 6 | rain rolling mean | poisson | 4 | 1.00 | 1 | 3.969 | 8.540 |
| 7 | rain rolling mean | poisson | None | 1.00 | 5 | 3.971 | 8.677 |
| 8 | rain rolling mean | poisson | None | 0.66 | 5 | 3.975 | 8.672 |
| 9 | rain lags 1-4 | poisson | 8 | 0.66 | 5 | 3.977 | 8.768 |

All 10 use the Poisson criterion, and 9 of the 10 use `min_samples_leaf = 5`. The spread from #0 to #9 is only 0.015 cases per week.

---

## Cell 6 (code): Tuning sensitivity plot

**What it does:** For each setting (feature set, `max_depth`, `min_samples_leaf`, `max_features`, `criterion`), it plots the mean CV MAE of each value, averaged over all the other settings. This shows which settings actually matter.

**Result:** A row of 5 small dot plots titled *"Random forest tuning: average CV MAE by setting (lower is better)"*. The image isn't reproduced here; open the notebook to see it.

---

## Cell 7 (markdown): Interpretation of tuning

**What it says:** The best forest uses the rainfall rolling mean, the Poisson criterion, `max_depth = 8`, `min_samples_leaf = 5` and `max_features = 0.66` (CV MAE 3.96). The exact settings matter very little: the top 10 are within about 0.02 of each other. Using 4 separate rainfall lags or their mean makes almost no difference.

---

## Cell 8 (markdown): Heading 14.2, cross-validation

---

## Cell 9 (code): Cross-validation of the tuned forest

**What it does:** Reruns 5-fold CV with the best settings and compares each fold against the two baselines. The last column marks whether the forest beat **both** baselines in that fold.

**Result:**
```
Mean CV MAE: RF 3.96 | 4-week moving average 4.16 | Seasonal naive 7.57
```

| Fold | Eval period | Random forest | 4-wk moving avg | Seasonal naive | RF beats both? |
|---|---|---|---|---|---|
| 1 | 2010-02 to 2012-01 | 9.02 | 8.64 | 11.50 | No |
| 2 | 2012-01 to 2014-01 | 5.56 | 6.54 | 9.30 | Yes |
| 3 | 2014-01 to 2016-01 | 1.57 | 1.38 | 7.46 | No |
| 4 | 2016-01 to 2018-01 | 1.74 | 2.01 | 5.42 | Yes |
| 5 | 2018-01 to 2019-12 | 1.92 | 2.22 | 4.16 | Yes |

---

## Cell 10 (markdown): Interpretation of CV

**What it says:** On average the forest beats the moving average (3.96 vs. 4.16) and is far better than seasonal naive (7.57), but it wins in only 3 of 5 folds.
- **Worst fold (2010–2012):** this fold trained only on 2008–2010, so the forest couldn't forecast case counts as large as the 2011 outbreak (1,088 cases that year).
- **Fold 3 (2014–2016):** it loses narrowly to the moving average in this quiet period.

Its CV MAE (3.96) is worse than Poisson regression's (3.15), so **H2 is only partly supported**.

---

## Cell 11 (markdown): Heading 14.3, does rainfall add anything?

**What it does:** Introduces two checks of H1, the claim that lagged rainfall helps:
1. **Permutation importance:** shuffle one feature at a time in the test set and measure how much the MAE rises.
2. **Ablation:** retrain the forest without any rainfall features and compare the error.

---

## Cell 12 (code): Permutation importance

**What it does:** Fits the final forest on all of dev, then shuffles each feature in the test set 30 times and records the average increase in test MAE. For comparison it also reports the forest's built-in (impurity) importance. It plots a bar chart with the rainfall feature in maroon.

**Result:** A bar chart titled *"Permutation importance on the test set (rainfall in maroon)"* (see the notebook), plus this table:

| Feature | MAE increase when shuffled | std | Impurity importance |
|---|---|---|---|
| `cases_lag1` | **0.449** | 0.093 | 0.499 |
| `cases_ma4` | 0.246 | 0.061 | 0.317 |
| `pr_roll4` (rainfall) | 0.037 | 0.044 | 0.057 |
| `week_sin` | 0.025 | 0.034 | 0.086 |
| `week_cos` | 0.021 | 0.013 | 0.021 |
| `tave_lag1` | 0.012 | 0.015 | 0.019 |

---

## Cell 13 (code): Rainfall ablation

**What it does:** Removes every feature starting with `pr_` (rainfall), retrains with the same settings, and compares CV and test MAE with and without rainfall.

**Result:**

| | CV MAE | Test MAE |
|---|---|---|
| With rainfall | 3.962 | 1.601 |
| Without rainfall | 3.992 | 1.613 |

---

## Cell 14 (markdown): Interpretation of importance and ablation

**What it says:**
- The forest relies almost entirely on **recent cases**. Shuffling `cases_lag1` raises the test MAE by about 0.45, and shuffling `cases_ma4` raises it by about 0.25.
- Shuffling rainfall raises it by only about 0.04, and that error bar overlaps zero.
- Removing rainfall changes the error by only 0.03 (CV) and 0.01 (test).
- So for the random forest, the H1 null hypothesis ("lagged rainfall adds nothing") **cannot be rejected**.

This differs from Poisson, where rainfall 2–3 weeks earlier was significant. A likely reason is that rainfall's effect is gradual and roughly linear, which a regression captures with one coefficient. A forest with about 600 training weeks spends its splits on the much stronger case-history signal instead.

---

## Cell 15 (markdown): Heading 14.4, test set

**What it does:** Explains that the tuned forest is refit on all of 2008–2019 and scored once on 2020–2022. If the Poisson predictions file is in the folder, Poisson is added to the comparison.

---

## Cell 16 (code): Test-set scores

**What it does:** Scores the forest and both baselines on the test set. It would also add Poisson from `predictions_poisson_and_baselines.csv`, but that file wasn't in the folder for this run, so the table has no Poisson row.

**Result:**

| Model | MAE | RMSE |
|---|---|---|
| Random forest | **1.60** | **2.41** |
| 4-week moving average | 1.61 | 2.42 |
| Seasonal naive | 4.55 | 6.71 |

---

## Cell 17 (code): Actual vs. predicted plot

**What it does:** Plots weekly actual cases for 2020–2022 (black) against the random forest (maroon) and the 4-week moving average (blue).

**Result:** A line chart titled *"Test period (2020–2022): actual vs. random forest"* (see the notebook).

---

## Cell 18 (markdown): Interpretation of test results

**What it says:** The forest and the moving average are effectively **tied** (MAE 1.60 vs. 1.61, RMSE 2.41 vs. 2.42). Poisson had a similar MAE (1.63) but a lower RMSE (2.25). So the forest doesn't clearly beat the baselines, and **H1 is not supported** for this model.

The plot shows why. The forest mostly echoes last week's count, so each spike appears about one week late. For example, the December 2021 peak of 17 cases is forecast as about 13 the following week. It sometimes overshoots after a spike (November 2022).

---

## Cell 19 (markdown): Heading 14.5, sensitivity

**What it does:** Introduces three robustness checks:
- forecasting 2 and 3 weeks ahead
- the pandemic years (2020–2021) vs. 2022
- results without the busiest weeks

The 98th-percentile cutoff used for Poisson removed no test weeks, so this check drops the **top 5% of test weeks** instead.

---

## Cell 20 (code): Sensitivity checks

**What it does:**
1. **Horizon:** reruns the forest and baselines on the 2- and 3-week-ahead feature tables, with the same tuned settings.
2. **Period:** splits the test MAE into 2020–2021 and 2022.
3. **Largest weeks:** computes MAE on all test weeks, with the top 5% removed, and on the top 5% alone.

**Result:**

*MAE by horizon (weeks ahead)*

| Horizon | Random forest | 4-wk moving avg | Seasonal naive |
|---|---|---|---|
| 1 | 1.60 | 1.61 | 4.55 |
| 2 | 1.85 | 1.82 | 4.55 |
| 3 | 2.06 | 1.97 | 4.55 |

*MAE by period*

| Model | 2020–2021 | 2022 |
|---|---|---|
| Random forest | 1.53 | **1.74** |
| 4-week moving average | **1.43** | 1.99 |
| Seasonal naive | 4.96 | 3.73 |

*MAE without the top 5% of test weeks (more than 8 cases; 7 weeks removed)*

| Model | All test weeks | Top 5% removed | Top 5% only |
|---|---|---|---|
| Random forest | 1.60 | 1.47 | **4.50** |
| 4-week moving average | 1.61 | 1.47 | 4.68 |
| Seasonal naive | 4.55 | 4.45 | 6.60 |

---

## Cell 21 (markdown): Interpretation of sensitivity and 14.6 summary

**What it says:**
- **Horizon:** the error grows from 1.60 to 1.85 to 2.06, and the forest falls slightly behind the moving average at 2 and 3 weeks ahead.
- **Period:** it is worse than the moving average in 2020–2021 but better in 2022, the same pattern as Poisson.
- **Largest weeks:** it ties the moving average once the 7 busiest weeks are removed, and it's slightly better on those 7 weeks because it reacts faster to a rising count.
- **H3 is only partly supported.**

Summary table:

| Question | Random forest result |
|---|---|
| Beats baselines on CV? (H2) | On average yes (3.96 vs. 4.16), but only in 3 of 5 folds; worse than Poisson (3.15) |
| Beats baselines on test? (H1) | No, tied with the moving average (1.60 vs. 1.61) |
| Does lagged rainfall help? (H1) | Hardly; removing it changes test MAE by 0.01 |
| Robust across horizons and periods? (H3) | Partly |

**Conclusion:** The random forest doesn't improve on Poisson regression. With about 600 training weeks its flexibility doesn't pay off, and it can't forecast outbreaks larger than those it has seen. Its main value is as a check: given the same features, a flexible model still finds recent cases, not rainfall, to be the dominant signal.

---

## Cell 22 (code): Save predictions

**What it does:** Saves the forest's test-set predictions (date, model, horizon, actual, predicted) to `predictions_random_forest.csv`, so they can be compared with the other models.

**Result:** The CSV is written (156 rows). First 5 rows:

| date | model | horizon | actual | predicted |
|---|---|---|---|---|
| 2020-01-06 | Random forest | 1 | 7 | 1.60 |
| 2020-01-13 | Random forest | 1 | 1 | 5.21 |
| 2020-01-20 | Random forest | 1 | 1 | 2.22 |
| 2020-01-27 | Random forest | 1 | 3 | 1.12 |
| 2020-02-03 | Random forest | 1 | 0 | 1.09 |
