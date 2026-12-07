# Prakash et al. (2021) out-of-sample baseline — S&P 500, 2018–2020

Adds the published out-of-sample classifier of Prakash, James, Menzies & Francis, "Structural clustering of
volatility regimes for dynamic trading strategies" (arXiv:2004.09963; Applied Mathematical Finance, 2022), Section 4,
to the S&P 500 held-out test in `~/math465_writeup`. No project file was modified.

Run: `python3 prakash_oos.py` (about 3 minutes). Inputs: `~/sp500_daily_2007_2020.csv`, `~/math465proj.py` (read only).

## Files

| Path | What it is |
|---|---|
| `prakash_oos.py` | New code: Section 4 classifier, validation, test, table and figure |
| `tune_t_base.py` | Copy of `math465_writeup/code/tune_t.py` up to the k-means baselines; paths changed, its retrospective Prakash block removed |
| `lib/prakash_lib.py`, `lib/mood.py` | Copies of the project's Mood-test CPM and spectral clustering (path changed only) |
| `lib/thresholds.npy`, `lib/thresholds.py` | Mood CPM thresholds for ARL0 = 10,000, regenerated with the project's own script (seed 0, 200,000 simulations) |
| `results/test_results.csv` | Test metrics for all methods |
| `results/test_labels.csv` | Every method's daily test-period label |
| `results/prakash_validation_grid.csv`, `prakash_validation_fits.csv` | Validation scores per (k option, lookback, n) and the fitted segmentations per fold |
| `results/selection.json` | Chosen settings and the test-time fit (change points, k) |
| `figures/test_results_table.{png,pdf}` | Results table |
| `figures/test_period_regimes.{png,pdf}` | Test-period regimes for every method |

## What Section 4 of the paper specifies

- Fit the Mood-test CPM (ARL0 = 10,000, at least 30 observations before a new change point) and spectral clustering
  (W1 between segment return distributions, self-tuning affinity with K = ⌈√m⌉, L_sym, eigengap k) on the **prior 4 years**.
- On each new day, take the distribution of the **last n daily returns**, n between 20 and 30 (n chosen on the training
  window by in-sample Sharpe ratio).
- Assign it the regime of the **nearest historical segment** (1-nearest neighbour over segments, not centroids).

The paper gives no formal algorithm, does not name the distance used in Section 4, and does not say whether the CPM
is re-run on new data. The implementation here uses no change-point detection on test data at all.

## Leakage controls

- Change points, clusters and regime ordering are fitted only on data up to the end of the training period
  (validation folds: 2010 and 2014; test: 2017).
- A day's label uses only returns up to and including that day.
- The baseline's settings were chosen on the two walk-forward validation folds before the test set was scored, and the test
  set was scored once.
- Silhouette uses the same W1 window distance and the same scaling (medians from training windows) as `tune_t.py`;
  η² uses the same forward 20-day realised volatility, truncated so it never reaches past the period end.

## Deviations from the published method

| # | Deviation | Why |
|---|---|---|
| 1 | Distance for new windows is W1 | Section 4 says only "a metric"; W1 is the paper's segment metric (Section 2.2) |
| 2 | n is chosen on validation by the mean rank of silhouette and forward-vol η² (ties: silhouette), not by in-sample Sharpe | There is no trading strategy here; this is the diffusion map's own selection rule minus its subsample-stability criterion, which has no direct analogue for change-point segments |
| 3 | Lookback ∈ {4 years (published), all training history} is a tuned setting | Controlled comparison with the diffusion map, which uses all training history. With fixed k, validation chose the published 4 years. With eigengap k, the 4-year window was ineligible (below) |
| 4 | Fixed k = 3 variant | Controlled comparison; the eigengap variant is the published choice |
| 5 | Configurations that put every validation day in one regime on any fold are excluded | With a 4-year lookback ending in 2014 the CPM finds only 3 segments and the eigengap gives k = 1, so silhouette is undefined; averaging would otherwise ignore that fold |
| 6 | One fit at the end of 2017, no refit inside the test period | The paper refits every 4 years; the test period is 3 years |
| 7 | Regimes ranked by pooled daily volatility of their training segments; the highest-volatility regime is "turbulent" | Same convention as the other methods |
| 8 | ^GSPC closes 2007–2020 instead of SPY adjusted closes 2008–2020; CPM thresholds simulated here | Same data as the rest of the project; the paper gives ARL0 but not the thresholds |

## Results (test period 2018–2020, fit on 2007–2017)

| Method | k | Silhouette | Forward-vol η² | COVID flagged | Switches |
|---|---|---|---|---|---|
| Ours, t = 500 (validation-selected) | 3 | 0.473 | 0.144 | 11 Mar 2020 | 14 |
| Ours, t = 100 (original configuration) | 3 | **0.488** | 0.156 | 11 Mar 2020 | 13 |
| Prakash et al. OOS, fixed k (n = 29, 4-year lookback) | 3 | 0.296 | 0.199 | 9 Mar 2020 | 18 |
| Prakash et al. OOS, eigengap k (n = 26, all history) | 2 | 0.725* | 0.151 | **6 Mar 2020** | 6 |
| k-means, volatility | 3 | 0.477 | 0.139 | 16 Mar 2020 | 10 |
| k-means, vol + skew + kurtosis | 3 | 0.090 | **0.204** | 13 Mar 2020 | 28 |

\* Not comparable with the k = 3 rows: silhouette and η² both depend on the number of clusters. Bold marks the best among k = 3 methods.

## Interpretation

- **Like for like (k = 3), the published classifier is a strong real-time baseline.**
  - It explains more forward volatility than the diffusion map: η² 0.199 vs 0.144 (t = 500) and 0.156 (t = 100).
  - It flags COVID two trading days earlier (9 vs 11 March).
  - Its clusters are much less separated in window space (silhouette 0.296 vs 0.473–0.488), and it switches more often (18 vs 13–14).
- **The eigengap version chooses 2 regimes** when fitted on 2007–2017. In effect it becomes a calm/crisis detector:
  - It is the earliest to flag COVID (6 March) and the most persistent (6 switches).
  - It also flags the December 2018 sell-off.
  - Its η² (0.151) sits between the two diffusion settings.
- **The earlier COVID flags are partly a window-length effect.** Prakash's windows are 26–29 days against our 59-day windows,
  so they react sooner by construction. The writeup reports that recency weighting (h = 45) moves our flag to 10 March.
- **No method wins every metric.**
  - The diffusion map has the best-separated k = 3 clusters.
  - k-means on moments and Prakash (fixed k) explain the most forward volatility.
  - Prakash is earliest on COVID.
  - Volatility-only k-means is the most persistent of the k = 3 methods.

## Limitations

- One test period and one asset. The COVID dates come from a single event and differ by 2–5 trading days, so they carry no statistical weight.
- Silhouette is computed in the diffusion map's own feature space (W1 between 59-day return and volatility windows).
  This favours methods that cluster in that space. Prakash's 26–29-day windows and segments are not evaluated in their own geometry.
- Silhouette and η² change with k, so the eigengap row cannot be ranked against the k = 3 rows on those metrics.
- The baseline's validation used 2 of the diffusion map's 3 criteria (no stability term), and n was not tuned by Sharpe as in the paper.
- With a 4-year lookback the CPM finds very few segments (3 to 8), so the fitted regimes rest on a handful of distributions.

## Implications for the paper

- The writeup says the baseline's advantage "depends on retrospectively relabelling days", and that under causal labelling our method wins every experiment (ARI 0.46 vs 0.18).
  That comparison uses **our causal adaptation** of the baseline (each day gets the label of the CPM segment current on that day).
  It is **not** the authors' published out-of-sample procedure. On real data, the published procedure is fully causal and competitive.
- Suggested wording: present the causal baseline as an adaptation, and acknowledge that Prakash et al.'s Section 4 classifier performs comparably out of sample.
  Better still, add the Section 4 classifier to the synthetic benchmark before claiming real-time superiority.
- Claims that remain supported on the S&P test:
  - best cluster separation among k = 3 methods (with the feature-space caveat);
  - fewer switches than the Prakash fixed-k classifier and moment k-means;
  - flagging COVID before both k-means baselines.
