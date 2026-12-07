"""Random search for the recency half-life h of the weighted diffusion map, on synthetic data with known regimes.

Tuning set: 10 new series per experiment (seeds not used before). Test set: the original 25 per experiment.
Objective: mean all-days ARI across experiments. Guardrails: clean-days ARI and extra switches vs h = inf.
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(v, "1")
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari

HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)
import synth as S

GRID = (np.arange(200) + 0.5) / 200
T_DIFF = 100
CAP = 150                                           # delay cap when the label never switches to the new regime


def weighted_quantiles(values, h):
    """Rows are windows in time order (oldest first); newest value has the largest weight. h=inf -> equal."""
    n = values.shape[1]
    w = np.ones(n) if np.isinf(h) else 2.0 ** (-(n - 1 - np.arange(n)) / h)
    o = np.argsort(values, 1)
    v = np.take_along_axis(values, o, 1)
    cw = np.cumsum(w[o], 1)
    cw /= cw[:, -1:]
    idx = np.array([np.searchsorted(c, GRID) for c in cw])
    return np.take_along_axis(v, np.minimum(idx, n - 1), 1)


def diffusion_weighted(win, h, t=T_DIFF):
    vol = np.lib.stride_tricks.sliding_window_view(win, S.VOL_DAYS, axis=1).std(-1, ddof=1)
    A = S.self_tuning(S.pairwise_w1(weighted_quantiles(win, h))) * S.self_tuning(S.pairwise_w1(weighted_quantiles(vol, h)))
    deg = A.sum(1)
    lam, vec = np.linalg.eigh(A / np.sqrt(np.outer(deg, deg)))
    o = np.argsort(lam)[::-1]
    lam, phi = lam[o], vec[:, o] / np.sqrt(deg / deg.sum())[:, None]
    return KMeans(S.K, n_init=20, random_state=0).fit_predict(lam[1:S.N_COMP + 1] ** t * phi[:, 1:S.N_COMP + 1])


def scores(truth_all, ends, lab):
    tr = truth_all[ends]
    change = np.r_[0, np.flatnonzero(np.diff(truth_all)) + 1]
    last = change[np.searchsorted(change, ends, side="right") - 1]
    clean = ends - last >= S.WINDOW - 2
    # Map predicted clusters to true regimes (Hungarian on the confusion matrix) to measure delay
    C = pd.crosstab(lab, tr)
    rows, cols = linear_sum_assignment(-C.to_numpy())
    mapped = pd.Series(lab).map({C.index[r]: C.columns[c] for r, c in zip(rows, cols)}).to_numpy()
    delays = []
    for c in change[1:]:
        if c < ends[0]:
            continue
        p = np.searchsorted(ends, c)
        nxt = change[change > c]
        stop = min(np.searchsorted(ends, nxt[0]) if len(nxt) else len(ends), p + CAP)
        hit = np.flatnonzero(mapped[p:stop] == truth_all[c])
        delays.append(hit[0] if len(hit) else min(CAP, stop - p))
    true_sw = int((np.diff(tr) != 0).sum())
    pred_sw = int((np.diff(lab) != 0).sum())
    return {"ARI all": ari(tr, lab), "ARI clean": ari(tr[clean], lab[clean]),
            "delay (days)": np.mean(delays) if delays else np.nan, "extra switches": pred_sw - true_sw}


def run(exp, seed, hs):
    rng = np.random.default_rng(seed)
    r, truth = S.simulate(S.EXPERIMENTS[exp], rng)
    win = np.lib.stride_tricks.sliding_window_view(r, S.WINDOW - 1)
    ends = np.arange(S.WINDOW - 2, S.T)
    return [{"experiment": exp, "seed": seed, "h": h, **scores(truth, ends, diffusion_weighted(win, h))} for h in hs]


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(42)
    hs = sorted(np.round(np.exp(rng.uniform(np.log(2), np.log(120), 16)), 1).tolist()) + [np.inf]
    exps = list(S.EXPERIMENTS)
    tune_jobs = [(e, 1000 * i + 500 + s) for i, e in enumerate(exps) for s in range(10)]
    res = Parallel(n_jobs=6)(delayed(run)(e, s, hs) for e, s in tune_jobs)
    tune = pd.DataFrame([x for rr in res for x in rr])
    per_h = tune.groupby("h")[["ARI all", "ARI clean", "delay (days)", "extra switches"]].mean()
    base = per_h.loc[np.inf]
    ok = (per_h["ARI clean"] >= base["ARI clean"] - 0.03) & (per_h["extra switches"] <= base["extra switches"] + 3)
    per_h["passes guardrails"] = ok
    best_h = per_h[ok]["ARI all"].idxmax()
    print(f"tuning done in {time.time() - t0:.0f}s on {len(tune_jobs)} series")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n===== TUNING (averaged over 4 experiments x 10 new series) =====")
        print(per_h.to_string())
        print("\nby experiment, ARI all days:")
        print(tune.pivot_table(index="h", columns="experiment", values="ARI all").to_string())
    print("\nchosen h:", best_h)
    tune.to_csv(f"{HERE}/tune_h_tuning.csv", index=False)

    test_jobs = [(e, 1000 * i + s) for i, e in enumerate(exps) for s in range(S.N_REPS)]
    res = Parallel(n_jobs=6)(delayed(run)(e, s, [best_h, np.inf]) for e, s in test_jobs)
    test = pd.DataFrame([x for rr in res for x in rr])
    test.to_csv(f"{HERE}/tune_h_test.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(f"\n===== TEST (original 25 series per experiment), h={best_h} vs h=inf =====")
        print(test.groupby(["experiment", "h"])[["ARI all", "ARI clean", "delay (days)", "extra switches"]].mean().to_string())
        print("\noverall:")
        print(test.groupby("h")[["ARI all", "ARI clean", "delay (days)", "extra switches"]].mean().to_string())
    print(f"\ntotal {time.time() - t0:.0f}s")
