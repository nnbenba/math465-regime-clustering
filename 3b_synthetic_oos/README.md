# Fully out-of-sample synthetic benchmark

The project's synthetic benchmark fitted every model on the whole 2,000-day series: the rolling windows were causal,
but the affinity matrix, eigendecomposition and cluster centroids all used every day.
This folder repeats the benchmark with all fitting restricted to days 0–999. Every method is then scored on days
1000–1999, which none of them saw during fitting. Prakash et al.'s published Section 4 classifier is the main baseline.
No file in `~/math465_writeup`, `~/math465_prakash_oos` or the paper was modified.

## How to run

Run these in order (about 6 minutes in total):

1. `python3 tune_prakash.py`
2. `python3 verify_no_leakage.py`
3. `python3 run_benchmark.py`
4. `python3 make_outputs.py`

| File | Contents |
|---|---|
| `oos_lib.py` | Train/test split; fitting and prediction for every method; scoring |
| `tune_prakash.py` | Tunes Prakash's window length n on the 40 tuning series |
| `verify_no_leakage.py` | Empirical leakage checks (output in `results/leakage_checks.txt`) |
| `run_benchmark.py` | 100 held-out series out of sample, the full-sample reference and the Wilcoxon tests |
| `make_outputs.py` | Tables and figures |
| `lib/` | Unmodified copies of the project's `synth.py`, `tune_h.py`, `prakash_lib.py`, `mood.py` and `thresholds.npy` (data paths only changed) |
| `results/` | Per-series and aggregate CSVs, Wilcoxon tests, regime diversity, tuning grid, run log |
| `figures/1_aggregate_table` | Aggregate results |
| `figures/2_ari_by_experiment_table` | ARI by experiment type |
| `figures/3_ari_by_experiment_bars` | Grouped bar chart |
| `figures/4_representative_series` | Test-period visualisation |
| `figures/5_fullsample_vs_oos_table` | Full-sample vs out-of-sample comparison |

## Design

- **Series and split:** the same 100 held-out series as the paper (seeds 0–24, 1000–1024, 2000–2024 and 3000–3024; 25 per
  experiment type). Each is split into days 0–999 for training and 1000–1999 for testing.
- **Tuning series:** the 40 tuning series (seeds x500–x509) are used only to tune Prakash's n.
- **Ours:** the weighted diffusion map with h = 45.1 and α = 0.8, unchanged.
  - **Fitting:** it is fitted on the 942 training windows (windows ending on days 58–999).
  - **Configurations:** t = 100 and t = 500 are both reported as fixed, predetermined configurations; no choice between them is made.
  - **Test days:** each test window is embedded with the Nyström extension, using the training self-tuning scales and the
    new point's own K-th-nearest-neighbour distance to the training set (the same rule as `tune_t.py`). It is then
    assigned to the nearest frozen k-means centroid.
- **Prakash et al. (Section 4):** the Mood-test change-point detector (ARL0 = 10,000) and spectral clustering are run on
  the training returns only. Each test day takes the empirical distribution of its last n returns and gets the cluster
  of the W₁-nearest training segment. It never re-detects change points on test data and never relabels past days.
  - k = 3 is the primary, controlled comparison.
  - The eigengap choice of k is reported separately.
  - n was tuned over the published range 20–30 on the tuning series. The tuning objective is mean all-days ARI, with clean-days ARI
    as the tie-break, which is the same objective the project used for h and α. It chose n = 30 for both variants.
    Because 30 is the edge of that range, a sensitivity row tunes n over 20–59 as well, which chose n = 45.
- **k-means baselines:** volatility alone, and volatility with skewness and kurtosis. The scaler and centroids are fitted
  on the training windows; test windows are transformed and assigned to the nearest centroid.
- **Scoring:** every method is scored on the same 1,000 test days (1000–1999) with the project's own four measures
  (`tune_h.scores`).
  - ARI does not depend on which cluster is called which regime.
  - Delay needs a cluster-to-regime mapping. It is fixed by Hungarian matching of each method's training labels against
    the training ground truth, and frozen before testing. Ground truth is never used to fit a model.
- **Significance:** paired Wilcoxon signed-rank tests compare each of our configurations with every other method, over all 100 series and within each
  experiment type, for all four metrics (`results/wilcoxon.csv`).

## Leakage verification (`results/leakage_checks.txt`, all passed)

The checks ran on 8 held-out series, 2 per experiment type.

1. **Test returns never reach the fitted models.** Every test return was replaced with unrelated heavy-tailed noise,
   and the models were refitted through the benchmark's own entry point, which receives the full series. All 21 fitted
   objects per series were bit-identical:
   - our method's W₁ features, affinity matrix, self-tuning scales, eigenvalues and eigenvectors, and centroids at t = 100 and t = 500;
   - Prakash's segments, segment lengths and segment clusters, for both k options;
   - both k-means scalers and centroids.
2. **Test-period truth never reaches the mappings.** Randomising the test-period ground truth left every cluster-to-regime mapping unchanged.
3. **Labels are causal.** For 25 random test days per series, replacing every return after day d changed no method's
   label on day d.
4. **Hyperparameters are clean.** The tuning seeds and held-out seeds are disjoint (asserted). t, h and α are fixed constants.

What these checks cover: the training-window self-tuning scales, the affinity, the eigendecomposition, the k-means
centroids, the scaler and change-point detection all use training returns only. A test window may contain returns from the last
58 training days, which are past data at prediction time.

## Results: 100 held-out series, test days 1000–1999

| Method | ARI, all days | ARI, clean days | Delay (days) | Extra switches | p vs ours, t = 100 (ARI all) |
|---|---|---|---|---|---|
| **Ours, t = 100** | 0.379 | **0.594** | 32.8 | +14.1 | — |
| **Ours, t = 500** | **0.380** | **0.594** | 32.4 | +15.7 | 0.51 |
| Prakash et al. (k = 3, n = 30) | 0.291 | 0.368 | **31.4** | +27.9 | < 0.001 |
| Prakash et al. (eigengap k, n = 30) | 0.109 | 0.136 | 53.0 | +5.2 | < 0.001 |
| k-means, volatility | 0.311 | 0.510 | 34.7 | +17.7 | < 0.001 |
| k-means, vol + skew + kurtosis | 0.188 | 0.296 | 38.8 | +18.1 | < 0.001 |
| Prakash et al. (k = 3, n = 45, sensitivity) | 0.293 | 0.426 | 36.2 | +17.8 | < 0.001 |

All-days ARI by experiment, with the mean difference between ours (t = 100) and Prakash (k = 3) and its Wilcoxon p:

| Method | Vol only | Vol (GARCH) | Shape only | Vol + shape |
|---|---|---|---|---|
| Ours, t = 100 | 0.50 | **0.29** | 0.20 | **0.52** |
| Ours, t = 500 | **0.52** | 0.28 | **0.23** | 0.49 |
| Prakash et al. (k = 3) | 0.48 | 0.26 | 0.10 | 0.33 |
| Prakash et al. (eigengap k) | 0.13 | 0.11 | 0.07 | 0.12 |
| k-means, volatility | 0.45 | 0.25 | 0.13 | 0.41 |
| k-means, vol + skew + kurtosis | 0.14 | 0.14 | 0.11 | 0.36 |
| Ours − Prakash (k = 3), p | +0.03, p = 0.77 | +0.03, p = 0.045 | +0.10, p = 0.034 | +0.19, p = 0.002 |

- **Clean-days ARI:** ours beats Prakash (k = 3) in all four experiment types (p ≤ 0.009 each).
- **Against volatility-only k-means:** ours is better overall (+0.07, p < 0.001). It is significant in the vol-only
  (p = 0.001) and vol + shape (p = 0.002) experiments, but not in GARCH (p = 0.07) or shape-only (p = 0.10).
- **Delay:** Prakash (k = 3) is 1.5 days faster than ours (p = 0.07, not significant).
- **Switches:** ours switches far less (13.8 fewer extra switches, p < 0.001).
- **t = 100 vs t = 500:** no significant difference on any metric (smallest p = 0.30, for extra switches).

## Full-sample vs fully out-of-sample (all-days ARI)

| Method | Paper (full sample, all days) | Full sample, test days | Out of sample, test days | Change |
|---|---|---|---|---|
| Ours, t = 100 | 0.46 | 0.456 | 0.379 | −0.077 |
| Ours, t = 500 | — | 0.448 | 0.380 | −0.069 |
| Prakash et al. (k = 3)* | 0.42 | 0.410 | 0.291 | −0.119 |
| k-means, volatility | 0.34 | 0.342 | 0.311 | −0.031 |
| k-means, vol + skew + kurtosis | 0.21 | 0.213 | 0.188 | −0.025 |

\* The full-sample Prakash row uses hindsight segments; the out-of-sample row uses the Section 4 classifier.

- **Reproduction check:** re-running the original protocol reproduces the paper's numbers on all days (0.462, 0.415,
  0.345, 0.209), so the reused code behaves as before.
- **Clean-days ARI:** ours falls from 0.714 to 0.594 out of sample; Prakash falls from 0.456 to 0.368.
- **Why the flexible methods lose more:** fitting on 1,000 days instead of 2,000 costs the diffusion map and Prakash et al. more than the
  k-means baselines. Neither k-means baseline gets much benefit from seeing future data.

## Regime diversity (`results/series_diversity.csv`; no series excluded)

With regimes lasting 250 / 150 / 70 days on average, a 1,000-day half often misses one entirely:

- **Training halves:** 39 of 100 lack a regime (11 vol-only, 8 GARCH, 11 shape-only, 9 mixed). A model trained on such a series
  cannot know the missing regime exists.
- **Test halves:** 36 of 100 contain only two regimes.
- **Thin regimes:** 7 series have a regime with fewer than 60 training days.

Restricted to the 61 series whose training half contains all three regimes:

| Method | ARI, all days |
|---|---|
| Ours, t = 100 | 0.403 |
| Ours, t = 500 | 0.397 |
| Prakash et al. (k = 3) | 0.338 |
| k-means, volatility | 0.330 |
| Prakash et al. (eigengap k) | 0.121 |
| k-means, vol + skew + kurtosis | 0.155 |

The method ranking is unchanged.

On 1,000 training days the change-point detector finds a median of 4 segments (range 1–9), so Prakash's spectral
clustering often has only 3–5 points to cluster. The eigengap picks k = 1 in 50 series, k = 2 in 42 and k = 3 in 8,
which is why the eigengap variant does so poorly.

## Deviations from Prakash et al. (2021)

1. W₁ is used for the Section 4 distance, which the paper calls only "a metric". W₁ is the paper's segment metric.
2. n is tuned by ARI on separate synthetic tuning series, not by in-sample Sharpe ratio, because there is no trading
   strategy here. The search stays within the published range of 20–30; the n = 45 row is a labelled sensitivity check.
3. Fixed k = 3 is used for the controlled comparison; the eigengap variant, which is the published choice, is reported separately.
4. There is one fit per series and no periodic refit. The paper refits every 4 years, and the 1,000-day test period is about 4 years.
5. The change-point thresholds for ARL0 = 10,000 are simulated with the project's own script, because the paper does not list them.
6. Only for the delay metric, each Prakash cluster is mapped to a regime using its training-segment labels.

## Limitations

- **Missing regimes.** A third of the training halves lack a regime. That depresses every method's ARI, and it means
  the frozen cluster-to-regime mapping can be wrong. In the representative figure, for example, Prakash's cluster for
  the middle episode is mapped to regime 3 although the true regime is 2. This affects delay, not ARI.
- **Uneven tuning protocols.** h and α were tuned earlier with the full-sample protocol on the same tuning series and
  were not re-tuned out of sample, whereas Prakash's n was tuned out of sample. This asymmetry, if anything, favours the baseline.
- **Synthetic regimes of our own design.** One train/test split per series; no rolling refits.
- **No multiple-comparison correction.** The p-values are not corrected for the number of comparisons
  (6 methods × 5 scopes × 4 metrics per configuration).

## Implications for the paper's claims

- **Still supported:**
  - **Highest overall accuracy.** Ours has the highest overall ARI out of sample (0.38 vs 0.29 for Prakash k = 3 and 0.31
    for volatility k-means; p < 0.001).
  - **Clean-day advantage.** On clean days, the advantage over Prakash out of sample (0.59 vs 0.37) is larger than in the
    paper (0.70 vs 0.47).
  - **Shape-driven regimes.** The win on shape-driven regimes holds (vol + shape: 0.52 vs 0.33).
- **Needs restating:**
  - **Absolute numbers.** The paper's 0.46 ARI and 0.70 clean ARI come from models fitted on the full series. Report
    the out-of-sample figures (0.38 and 0.59), or label the full-sample results as in-sample clustering quality.
  - **The real-time claim.** "Under causal labelling our method outperforms it in every experiment (0.46 vs 0.18)"
    compares against our own causal adaptation of the baseline. Against the published Section 4 classifier, fully out of
    sample, ours is higher in every experiment and significantly so in three of four (vol-only: +0.03, p = 0.77), and the
    gap is smaller: 0.38 vs 0.29.
  - **The volatility-only case.** The paper says Prakash et al. are better on volatility-only regimes because of
    hindsight. This is now supported directly: without hindsight, their volatility-only advantage disappears (vol-only 0.48 vs
    our 0.50; GARCH 0.26 vs 0.29).
- **New, and worth stating:**
  - **Detection speed.** Prakash et al. detect changes about as fast as we do (31.4 vs 32.8 days, not significant)
    but with about twice as many spurious switches.
  - **Eigengap choice of k.** It is unreliable on 4-year training windows.
