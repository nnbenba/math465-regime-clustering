"""Idea 1: adaptive windows. A causal CPM-Mood detector runs day by day; once a change at location tau is detected
(by day d), windows ending at d or later down-weight days before tau by a factor rho (rho=0: hard cut, rho=1: current method),
applied only once at least m_min post-change days exist. Everything else = our method with alpha=0.8.
Tune (alarm level, m_min, rho, h) on tuning seeds; test on held-out seeds vs current method and the paper (hindsight and causal)."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(v, "1")
import sys, time, itertools
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)
import synth as S
from tune_h import scores, GRID
from mood import mood_max
THR = np.load(f"{HERE}/thresholds.npy")
ALPHA, T_DIFF, NW = 0.8, 100, S.WINDOW - 1
COL = {"ARL 10000": 1, "ARL 1000": 2}

def cpm_causal(x, col, startup=30):
    """Same algorithm as prakash_lib.cpm_mood; also records the day each change became known."""
    out, s, N, last = [], 0, startup, -1
    while N <= len(x):
        M, m = mood_max(x[s:N])
        if M > np.interp(N - s, THR[:, 0], THR[:, col]):
            s += int(m); last = max(last, N - 1); out.append((last, s)); N = s + startup
        else:
            N += 1
    return out

def known_cut(cps, ends):
    """Latest change location known by each window end day (-1 if none)."""
    cut = np.full(len(ends), -1)
    for det, loc in cps:
        cut[ends >= det] = loc
    return cut

def wquant(values, W):
    o = np.argsort(values, 1)
    v = np.take_along_axis(values, o, 1)
    cw = np.cumsum(np.take_along_axis(W, o, 1), 1); cw /= cw[:, -1:]
    idx = np.array([np.searchsorted(c, GRID) for c in cw])
    return np.take_along_axis(v, np.minimum(idx, values.shape[1] - 1), 1)

def labels(win, ends, cut, h, rho, m_min):
    starts = ends - (NW - 1)
    apply = (cut > starts) & (ends - cut + 1 >= m_min)
    def weights(n, first_day_offset):
        age = (n - 1 - np.arange(n))
        w = np.ones(n) if np.isinf(h) else 2.0 ** (-age / h)
        W = np.tile(w, (len(ends), 1))
        day = starts[:, None] + np.arange(n)[None, :] + first_day_offset
        W[(day < cut[:, None]) & apply[:, None]] *= rho
        return W
    vol = np.lib.stride_tricks.sliding_window_view(win, S.VOL_DAYS, axis=1).std(-1, ddof=1)
    Ar = S.self_tuning(S.pairwise_w1(wquant(win, weights(NW, 0))))
    Av = S.self_tuning(S.pairwise_w1(wquant(vol, weights(vol.shape[1], 0))))   # a vol value counts as pre-change if its first day is
    A = Ar ** (2 * ALPHA) * Av ** (2 * (1 - ALPHA)) + 1e-300
    deg = A.sum(1)
    lam, vec = np.linalg.eigh(A / np.sqrt(np.outer(deg, deg)))
    o = np.argsort(lam)[::-1]; lam, vec = lam[o], vec[:, o]
    phi = vec / np.sqrt(deg / deg.sum())[:, None]
    return KMeans(S.K, n_init=20, random_state=0).fit_predict(lam[1:S.N_COMP+1] ** T_DIFF * phi[:, 1:S.N_COMP+1])

def run(exp, seed, configs, with_paper=False):
    r, truth = S.simulate(S.EXPERIMENTS[exp], np.random.default_rng(seed))
    win = np.lib.stride_tricks.sliding_window_view(r, NW)
    ends = np.arange(S.WINDOW - 2, S.T)
    cps = {a: cpm_causal(r, c) for a, c in COL.items()}
    out = []
    for (arl, m_min, rho, h) in configs:
        lab = labels(win, ends, known_cut(cps[arl], ends), h, rho, m_min)
        out.append({"experiment": exp, "seed": seed, "config": (arl, m_min, rho, h), **scores(truth, ends, lab)})
    if with_paper:
        import prakash_lib as pl
        p = pl.prakash(pd.Series(r), k=S.K)
        assert [c for _, c in cps["ARL 10000"]] == list(p["cps"]), "CPM mismatch"
        out.append({"experiment": exp, "seed": seed, "config": "Paper (hindsight boundaries)", **scores(truth, ends, p["labels"].to_numpy()[ends])})
        n_known = np.array([sum(det <= d for det, _ in cps["ARL 10000"]) for d in range(S.T)])
        out.append({"experiment": exp, "seed": seed, "config": "Paper (causal boundaries)", **scores(truth, ends, np.asarray(p["seg_labels"])[n_known][ends])})
    return out

BASE = ("ARL 10000", 0, 1.0, 45.1)          # rho=1 -> no cut: current method with alpha=0.8
if __name__ == "__main__":
    t0 = time.time(); exps = list(S.EXPERIMENTS)
    cols = ["ARI all", "ARI clean", "delay (days)", "extra switches"]
    grid = [BASE] + list(itertools.product(["ARL 10000", "ARL 1000"], [10, 20], [0.0, 0.2], [45.1, np.inf]))
    tune = pd.DataFrame([x for rr in Parallel(n_jobs=6)(delayed(run)(e, 1000*i+500+s, grid) for i, e in enumerate(exps) for s in range(10)) for x in rr])
    tune["config"] = tune["config"].astype(str)
    tune.to_csv(f"{HERE}/tune_adaptive_tuning.csv", index=False)
    per = tune.groupby("config")[cols].mean(); base = per.loc[str(BASE)]
    per["ok"] = (per["ARI clean"] >= base["ARI clean"] - 0.03) & (per["extra switches"] <= base["extra switches"] + 3)
    best_s = per[per.ok]["ARI all"].idxmax()
    best = next(g for g in grid if str(g) == best_s)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print(f"tuning {time.time()-t0:.0f}s\n===== TUNING (40 series) =====")
        print(per.sort_values("ARI all", ascending=False).to_string())
        print("\nARI all by experiment (top 6 + base):")
        piv = tune.pivot_table(index="config", columns="experiment", values="ARI all")
        print(piv.loc[list(per.sort_values("ARI all", ascending=False).index[:6]) + [str(BASE)]].to_string())
    print("\nchosen:", best)
    test = pd.DataFrame([x for rr in Parallel(n_jobs=6)(delayed(run)(e, 1000*i+s, [BASE, best], True) for i, e in enumerate(exps) for s in range(25)) for x in rr])
    test["config"] = test["config"].astype(str)
    test.to_csv(f"{HERE}/tune_adaptive_test.csv", index=False)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print("\n===== TEST (100 held-out series) =====")
        print(test.groupby("config")[cols].mean().to_string())
        for c in cols:
            print(f"\n{c}:"); print(test.pivot_table(index="config", columns="experiment", values=c).to_string())
        for c in ["ARI all", "ARI clean", "delay (days)"]:
            p = test.pivot_table(index=["experiment", "seed"], columns="config", values=c)
            for other in [str(BASE), "Paper (hindsight boundaries)", "Paper (causal boundaries)"]:
                d = (p[best_s] - p[other]).dropna()
                print(f"\nWilcoxon {c}: adaptive minus {other}: overall {d.mean():+.3f} p={wilcoxon(d).pvalue:.3f}")
                for e, g in d.groupby(level=0):
                    print(f"  {e[:26]:26s} {g.mean():+.3f} p={wilcoxon(g).pvalue if (g != 0).any() else 1:.3f} better {((g > 0) if c != 'delay (days)' else (g < 0)).sum()}/{len(g)}")
    print(f"total {time.time()-t0:.0f}s")
