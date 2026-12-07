"""All methods on the held-out synthetic series (25 per experiment), scored with the same four measures."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(v, "1")
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)
import synth as S
from tune_h import diffusion_weighted, scores

METHODS = ["Diffusion, h=45 (ours, weighted)", "Diffusion, h=inf (ours, original)", "Prakash spectral (true k)",
           "Prakash spectral (eigengap k)", "k-means vol+skew+kurt", "k-means vol only"]


def run(exp, seed):
    import prakash_lib as pl
    r, truth = S.simulate(S.EXPERIMENTS[exp], np.random.default_rng(seed))
    win = np.lib.stride_tricks.sliding_window_view(r, S.WINDOW - 1)
    ends = np.arange(S.WINDOW - 2, S.T)
    ret = pd.Series(r)
    labels = {
        METHODS[0]: diffusion_weighted(win, 45.1),
        METHODS[1]: diffusion_weighted(win, np.inf),
        METHODS[2]: pl.prakash(ret, k=S.K)["labels"].to_numpy()[ends],
        METHODS[3]: pl.prakash(ret)["labels"].to_numpy()[ends],
        METHODS[4]: S.kmeans_feats(win, True),
        METHODS[5]: S.kmeans_feats(win, False),
    }
    return [{"experiment": exp, "seed": seed, "method": m, **scores(truth, ends, np.asarray(l))} for m, l in labels.items()]


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(e, 1000 * i + s) for i, e in enumerate(S.EXPERIMENTS) for s in range(25)]
    df = pd.DataFrame([x for rr in Parallel(n_jobs=6)(delayed(run)(e, s) for e, s in jobs) for x in rr])
    df.to_csv(f"{HERE}/synth_all.csv", index=False)
    cols = ["ARI all", "ARI clean", "delay (days)", "extra switches"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(f"finished in {time.time() - t0:.0f}s\n")
        print("===== OVERALL (100 series) =====")
        print(df.groupby("method")[cols].mean().reindex(METHODS).to_string())
        for c in cols:
            print(f"\n===== {c} by experiment =====")
            print(df.pivot_table(index="method", columns="experiment", values=c).reindex(METHODS).to_string())
        print("\n===== paired Wilcoxon: ours (h=45) minus each method, ARI all days =====")
        p = df.pivot_table(index=["experiment", "seed"], columns="method", values="ARI all")
        for e, g in p.groupby(level=0):
            print(e[:26].ljust(26), " | ".join(
                f"{m.split(' (')[0].replace('Diffusion, ', '')[:22]}: {(g[METHODS[0]] - g[m]).mean():+.2f} (p={wilcoxon(g[METHODS[0]] - g[m]).pvalue:.3f})"
                for m in METHODS[1:]))
