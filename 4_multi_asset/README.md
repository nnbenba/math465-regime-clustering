# Multi-asset rerun: commodities, tech and other assets

The paper's real-data experiments, rerun unchanged on 10 new assets plus the S&P 500 as reference. No file outside this
folder was modified; `1_original/math465proj.py` is executed as is with each asset's prices.

## How to run

```
python3 run_all.py          # all assets, about 10 minutes; or e.g. `python3 run_all.py GLD QQQ`
python3 make_outputs.py     # tables and figures
```

Data: `data/*.csv`, downloaded with `download_data.py` (yfinance) on 7 Dec 2026. `data/GSPC.csv` is a copy of
`1_original/sp500_daily_2007_2020.csv`, so the reference row reproduces the paper exactly (checked: test silhouette
0.488, η² 0.156, COVID flagged 11 Mar 2020, identical to `3a_prakash_oos`).

| File | What it is |
|---|---|
| `assets.py` | Assets, periods, splits, stress episodes |
| `pipeline.py` | The experiments, with the S&P-specific dates and paths turned into arguments (code copied from `compare3.py`, `quality.py`, `tune_t.py`, `prakash_oos.py`) |
| `lib/` | Mood-test CPM and Prakash et al. clustering, copied from `3a_prakash_oos/lib` (path only changed) |
| `results/<ticker>/` | Per asset: full-sample table, pairwise ARI, labels, out-of-sample test, t validation, settings |
| `results/summary_*.csv` | Cross-asset tables |
| `figures/1_full_sample_quality` | Silhouette, η², switches, stability by asset |
| `figures/2_crisis_capture` | Share of each stress episode in the turbulent regime |
| `figures/3_oos_test` | Out-of-sample test table, every asset and method |
| `figures/4_full_sample_regimes_all_assets` | Diffusion-map regimes (t = 100) for every asset |
| `figures/5_oos_by_asset` | Out-of-sample silhouette and forward-vol η² by asset |
| `figures/assets/` | Per asset: the paper's t = 1 / 10 / 100 figure and the test-period regime figure |

## Assets

| Group | Assets |
|---|---|
| Commodities | Gold (GLD), crude oil (USO), copper futures (HG=F), broad commodities (DBC) |
| Tech | Nasdaq-100 (QQQ), US tech sector (XLK) |
| Other | US financials (XLF), long Treasuries (TLT), developed ex-US equities (EFA), Bitcoin (BTC-USD) |

All use the paper's period (2007–2020) and splits (walk-forward folds ending 2010 and 2014, test 2018–2020), except
Bitcoin, which has no data before late 2014: 2015–2024, folds ending 2018 and 2020, validation to 2022, test 2023–2024.

## What was run (same as the paper)

- **Full sample (Section 4):** diffusion map at t = 1, 10, 100; Prakash et al. (k = 3 and eigengap k); k-means on volatility and on
  volatility, skew and kurtosis. Scored by silhouette in W1 window space, η² of log|r|, switches, share of stress episodes in the
  turbulent regime, and stability (ARI against the same method refitted without the first year; the paper's "rerun on 2008–2020").
- **Out of sample:** t chosen on the two walk-forward folds (silhouette, forward-vol η², subsample stability); Prakash et al.'s
  Section 4 classifier with n and lookback chosen on the same folds; k-means baselines. All fitted to the end of validation and
  scored once on the test period.
- **Not rerun:** the synthetic benchmark and its ablations. They use simulated series, so they do not depend on the asset.

## Results

### Full sample

| | S&P 500 (paper) | New assets |
|---|---|---|
| Silhouette: ours vs Prakash k = 3 | 0.46 vs 0.31 | Ours higher on 8 of 10 (not oil, copper) |
| Silhouette: ours vs k-means vol+skew+kurt | 0.46 vs 0.06 | Ours higher on all 10 |
| η² of log\|r\|: Prakash higher | 0.14 vs 0.10 | Prakash higher on 9 of 10 (not copper) |
| Switches: ours vs k-means vol+skew+kurt | 29 vs 71 | Ours fewer on 8 of 10 (not TLT, EFA) |
| Switches: ours vs Prakash k = 3 | 29 vs 18 | Prakash fewer on 8 of 10 |
| Stability (ARI vs refit) | 0.995 | ≥ 0.90 on 7 of 10; 0.85 DBC, 0.50 copper, 0.39 Bitcoin |
| Leading eigenvalues of P | 0.997, 0.992, 0.986 | Same pattern everywhere: no eigengap |

Crisis capture (`figures/2_crisis_capture`):
- The turbulent regime catches the GFC on every 2007–2020 asset (64–100%) and COVID on 9 of 10 (58–88%; copper 0%, whose
  COVID move was mild relative to 2008).
- Episodes specific to one asset are mostly missed by every method: the 2013 taper tantrum (TLT), Q4 2018 (QQQ, XLK, XLF),
  the 2015 China slowdown (copper), and most of the 2014–16 oil crash. These were long, grinding declines that sit in the
  "normal" regime next to 2008. Exceptions: the euro crisis on EFA (80%) and the 2013 gold crash, where ours is the only
  method that flags any of it (36%).
- Ours flags the S&P's Aug 2011 sell-off at 80%; that carries over only to assets where Aug 2011 was a big move for that
  asset (EFA 91%, TLT 86%, gold 63%), not to tech, financials or commodities.

### Out of sample (test 2018–2020)

Diffusion map at t = 100 against each k = 3 baseline, on the new assets (`results/summary_oos_wins.csv`):

| Metric | vs Prakash (fixed k) | vs k-means, volatility | vs k-means, vol+skew+kurt |
|---|---|---|---|
| Higher test silhouette | 8 of 8 | 3 of 9 | 7 of 9 |
| Higher forward-vol η² | 0 of 9 | 1 of 10 | 1 of 10 |
| Fewer switches | 9 of 9 | 4 of 10 | 9 of 10 |

(Counts below 10 exclude asset–baseline pairs that are not comparable: copper's Prakash fit has only 2 regimes, and on
Bitcoin our t = 100 model put every test day in one regime, so silhouette is undefined.)

COVID flag (first test day in the turbulent regime): on the S&P, ours is 11 Mar against 9 Mar for Prakash. On the new assets ours is
as early as or earlier than Prakash on 3 of 9 (USO tied, XLK and TLT by 1–3 days) and later on the rest, by a lot on gold
(13 Apr vs 5 Mar), DBC (21 Apr vs 20 Feb), XLF (1 Apr vs 10 Mar) and EFA (16 Mar vs 24 Feb). Copper never reaches the
turbulent regime under ours or either k-means.

The validation-selected t varies widely: 20 (TLT), 100 (copper), 200 (gold, oil, Bitcoin), 500 (S&P, DBC, XLK) and 1000 (QQQ,
XLF, EFA). As on the S&P, large t is usually preferred, and t = 100 and the selected t give similar test results.

## How this compares with the S&P 500 findings

**Holds up across assets**
- **No eigengap anywhere.** Fixing k = 3 was not specific to the S&P.
- **Better-separated clusters than Prakash et al. and moment k-means.** This holds in sample and out of sample on almost every asset.
- **Fewer switches than moment k-means.** Our labels are persistent, as the paper reports for the S&P.
- **Large GFC and COVID capture.** The 94% GFC and 81% COVID figures for the S&P are typical, not lucky.
- **Prakash et al. explain more of the variance of |r| (η²).** The paper's caveat generalises. Out of sample, ours never beats
  Prakash on forward-vol η², and beats moment k-means on it only once.

**Weaker than on the S&P**
- **Against volatility-only k-means, the S&P result does not generalise.** On the S&P, ours narrowly beat it on test
  silhouette (0.488 vs 0.477). On the new assets, volatility k-means is higher on 6 of 9, and its forward-vol η² is higher on 9 of 10.
  Out of sample on real data, most of what the diffusion map finds is a volatility ordering that one number per window
  already captures. This matches the paper's ablation: most of the gain comes from the representation, not the diffusion step.
- **Stability is not universal.** It is near 1 for equities and bonds, but 0.50 for copper and 0.39 for Bitcoin: dropping
  one year changes the regimes.
- **The COVID flag is not consistently early.** On the S&P, ours flagged COVID before both k-means baselines; on the new assets
  it is often later than Prakash, by up to two months on commodities.

**Asset-specific caveats**
- **Bitcoin.** Its volatility fell steadily over 2015–2024, so in the 2023–24 test period nearly every method labels almost
  every day calm (t = 100 puts all 731 days in one regime). With a drifting volatility level, regimes fitted on history do not
  transfer. A volatility-normalised representation, one of the paper's future-work items, would be the natural fix.
- **Copper.** Prices are continuous futures, so contract rolls add noise. The out-of-sample fit (2007–2017) has too few
  change points for Prakash to form 3 regimes, and the 2018–20 test has no move big enough to reach the turbulent regime, so
  forward-vol η² is near 0 for every method.
- **TLT.** It is the only asset where validation picked a small t (20), and the only one where moment k-means switches less
  than ours in full sample.

## Deviations from the paper's protocol

1. **Adjusted closes.** ETFs use the adjusted close (dividends and splits) in place of `Close`; for ^GSPC the two are identical.
   Without this, USO's 2020 reverse split would be a fake −88% return.
2. **Bitcoin period and splits.** Bitcoin uses 2015–2024 with shifted splits. It trades 7 days a week, so a 60-observation
   window covers about 2 months, not 3.
3. **Stability refit.** It drops the first year of each asset, the paper's "rerun on 2008–2020" for 2007–2020 data.
4. **Asset-specific episodes.** These are added to the crisis-capture table next to the paper's three (GFC, Aug 2011, COVID).
   Their dates are my choice, so treat them as qualitative.
5. **Eigengap variant.** If every Prakash eigengap configuration collapsed to one regime on a validation fold, the variant is
   omitted for that asset (same eligibility rule as `3a_prakash_oos`).
