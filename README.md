# Math 465 Project: Market Regime Clustering

Nesim Benba, Math 465, Fall 2026.

Clustering S&P 500 market regimes with a Wasserstein-distance affinity matrix and diffusion maps, compared against a k-means baseline and the Prakash et al. method, scored with the adjusted Rand index (ARI).

## Layout

The folders follow the order the project was built in.

| Folder | Stage | What's in it |
|---|---|---|
| `1_original/` | Original project (Oct to Nov 4) | `math465proj.py` (main script: Wasserstein affinity, diffusion-map clustering, k-means baseline, ARI), `sp500_daily_2007_2020.csv` (data), and the early notebook `Math 465 Project.ipynb` |
| `2_writeup/` | Paper (Nov 23, updated Dec 9 to the latest draft) | `writeup.tex` / `writeup.pdf`, figures (`fig_methods_real.pdf`, `fig_methods_synth.pdf`, `synth_ari.pdf`), and `code/` with the synthetic benchmarks and tuning scripts (`synth*.py`, `tune_*.py`, `compare*.py`, `quality.py`, `prakash_lib.py`, `mood.py`, `thresholds.py`) |
| `3a_prakash_oos/` | Follow-up (Nov 30) | Out-of-sample Prakash et al. baseline on real data (`prakash_oos.py`, `tune_t_base.py`), with results and figures. See its README. |
| `3b_synthetic_oos/` | Follow-up (Nov 30) | Fully out-of-sample synthetic benchmark (`run_benchmark.py`, `oos_lib.py`, `verify_no_leakage.py`, table and figure scripts), with results and figures. See its README. |

The `lib/` folders in the follow-up experiments are copies of the writeup code with only data paths edited. Scripts there were written to run from their original locations in the home folder (for example `~/math465proj.py` and `~/sp500_daily_2007_2020.csv`), so paths may need adjusting to run from this repo.
