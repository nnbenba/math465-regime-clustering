"""Idea 6: weighted product A = A_r^(2a) * A_v^(2(1-a)); a=0.5 is the current method. Tune a on tuning seeds, test on held-out."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(v, "1")
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)
import synth as S
from tune_h import weighted_quantiles, scores
H, T_DIFF = 45.1, 100
ALPHAS = [round(a, 2) for a in np.linspace(0, 1, 11)]

def embed(A):
    deg = A.sum(1)
    lam, vec = np.linalg.eigh(A / np.sqrt(np.outer(deg, deg)))
    o = np.argsort(lam)[::-1]; lam, vec = lam[o], vec[:, o]
    phi = vec / np.sqrt(deg / deg.sum())[:, None]
    return KMeans(S.K, n_init=20, random_state=0).fit_predict(lam[1:S.N_COMP+1] ** T_DIFF * phi[:, 1:S.N_COMP+1])

def run(exp, seed, alphas):
    r, truth = S.simulate(S.EXPERIMENTS[exp], np.random.default_rng(seed))
    win = np.lib.stride_tricks.sliding_window_view(r, S.WINDOW - 1)
    ends = np.arange(S.WINDOW - 2, S.T)
    vol = np.lib.stride_tricks.sliding_window_view(win, S.VOL_DAYS, axis=1).std(-1, ddof=1)
    Ar = S.self_tuning(S.pairwise_w1(weighted_quantiles(win, H)))
    Av = S.self_tuning(S.pairwise_w1(weighted_quantiles(vol, H)))
    out = []
    for a in alphas:
        A = Ar ** (2*a) * Av ** (2*(1-a)) + 1e-300
        out.append({"experiment": exp, "seed": seed, "alpha": a, **scores(truth, ends, embed(A))})
    return out

if __name__ == "__main__":
    t0 = time.time(); exps = list(S.EXPERIMENTS)
    cols = ["ARI all", "ARI clean", "delay (days)", "extra switches"]
    tune = pd.DataFrame([x for rr in Parallel(n_jobs=6)(delayed(run)(e, 1000*i+500+s, ALPHAS) for i, e in enumerate(exps) for s in range(10)) for x in rr])
    tune.to_csv(f"{HERE}/tune_alpha_tuning.csv", index=False)
    per = tune.groupby("alpha")[cols].mean(); base = per.loc[0.5]
    ok = (per["ARI clean"] >= base["ARI clean"] - 0.03) & (per["extra switches"] <= base["extra switches"] + 3)
    per["passes guardrails"] = ok
    best = per[ok]["ARI all"].idxmax()
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(f"tuning {time.time()-t0:.0f}s\n===== TUNING (40 series) ====="); print(per.to_string())
        print("\nARI all by experiment:"); print(tune.pivot_table(index="alpha", columns="experiment", values="ARI all").to_string())
    print("\nchosen alpha:", best)
    test = pd.DataFrame([x for rr in Parallel(n_jobs=6)(delayed(run)(e, 1000*i+s, sorted({0.5, best})) for i, e in enumerate(exps) for s in range(25)) for x in rr])
    test.to_csv(f"{HERE}/tune_alpha_test.csv", index=False)
    prev = pd.read_csv(f"{HERE}/synth_all.csv"); prev = prev[prev.method == "Diffusion, h=45 (ours, weighted)"].set_index(["experiment","seed"])["ARI all"]
    now = test[test.alpha == 0.5].set_index(["experiment","seed"])["ARI all"]
    print(f"sanity: alpha=0.5 vs earlier run max |diff| = {np.abs(prev - now.reindex(prev.index)).max():.2e}")
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print("\n===== TEST (100 held-out series) ====="); print(test.groupby("alpha")[cols].mean().to_string())
        for c in cols:
            print(f"\n{c}:"); print(test.pivot_table(index="alpha", columns="experiment", values=c).to_string())
    if best != 0.5:
        for c in ["ARI all", "ARI clean"]:
            p = test.pivot_table(index=["experiment","seed"], columns="alpha", values=c)
            d = p[best] - p[0.5]
            print(f"\nWilcoxon {c}, alpha={best} minus 0.5: overall {d.mean():+.3f} p={wilcoxon(d).pvalue:.3f}")
            for e, g in d.groupby(level=0): print(f"  {e[:26]:26s} {g.mean():+.3f} p={wilcoxon(g).pvalue:.3f} wins {(g>0).sum()}/25")
    print(f"total {time.time()-t0:.0f}s")
