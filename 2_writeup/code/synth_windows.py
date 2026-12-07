"""2x2 ablation with the paper's clustering step held fixed (self-tuning affinity, L_sym, k=3 smallest eigvecs, k-means):
   unit = CPM segments (paper) vs rolling 60-day windows (ours);  features = returns only (paper) vs returns x 5-day vol (ours)."""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(v, "1")
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wasserstein_distance, wilcoxon
from sklearn.cluster import KMeans
HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)
import synth as S
from tune_h import weighted_quantiles, scores

def paper_spectral(A):
    deg = A.sum(1)
    lam, U = np.linalg.eigh(np.eye(len(A)) - A / np.sqrt(np.outer(deg, deg)))
    return KMeans(S.K, n_init=20, random_state=0).fit_predict(U[:, :S.K])

def run(exp, seed):
    import prakash_lib as pl
    r, truth = S.simulate(S.EXPERIMENTS[exp], np.random.default_rng(seed))
    ends = np.arange(S.WINDOW - 2, S.T)
    vol_all = pd.Series(r).rolling(S.VOL_DAYS).std().to_numpy()
    out = {}
    # --- segments (paper) ---
    cps = pl.cpm_mood(r)
    b = [0, *cps, len(r)]
    segs = [(a, c) for a, c in zip(b[:-1], b[1:])]
    if len(segs) >= 3:
        D_r = np.array([[wasserstein_distance(r[a:c], r[x:y]) for x, y in segs] for a, c in segs])
        vs = [vol_all[a:c][~np.isnan(vol_all[a:c])] for a, c in segs]
        vs = [v if len(v) else np.array([np.nanmedian(vol_all)]) for v in vs]
        D_v = np.array([[wasserstein_distance(p, q) for q in vs] for p in vs])
        for name, A in [("Segments, returns only (= paper)", S.self_tuning(D_r)),
                        ("Segments, returns + vol", S.self_tuning(D_r) * S.self_tuning(D_v))]:
            seg_lab = paper_spectral(A)
            out[name] = np.repeat(seg_lab, [c - a for a, c in segs])[ends]
    else:  # same fallback as prakash_lib
        lab = np.repeat(np.arange(len(segs)), [c - a for a, c in segs])[ends]
        out["Segments, returns only (= paper)"] = out["Segments, returns + vol"] = lab
    # --- rolling windows (ours), unweighted ---
    win = np.lib.stride_tricks.sliding_window_view(r, S.WINDOW - 1)
    vol = np.lib.stride_tricks.sliding_window_view(win, S.VOL_DAYS, axis=1).std(-1, ddof=1)
    A_r = S.self_tuning(S.pairwise_w1(weighted_quantiles(win, np.inf)))
    A_v = S.self_tuning(S.pairwise_w1(weighted_quantiles(vol, np.inf)))
    out["Windows, returns only"] = paper_spectral(A_r)
    out["Windows, returns + vol"] = paper_spectral(A_r * A_v)
    return [{"experiment": exp, "seed": seed, "method": m, **scores(truth, ends, np.asarray(l))} for m, l in out.items()]

if __name__ == "__main__":
    t0 = time.time()
    jobs = [(e, 1000 * i + s) for i, e in enumerate(S.EXPERIMENTS) for s in range(25)]
    df = pd.DataFrame([x for rr in Parallel(n_jobs=6)(delayed(run)(e, s) for e, s in jobs) for x in rr])
    df.to_csv(f"{HERE}/synth_windows.csv", index=False)
    prev = pd.read_csv(f"{HERE}/synth_all.csv"); prev = prev[prev.method == "Prakash spectral (true k)"].set_index(["experiment","seed"])["ARI all"]
    now = df[df.method == "Segments, returns only (= paper)"].set_index(["experiment","seed"])["ARI all"]
    print(f"done {time.time()-t0:.0f}s; max |diff| vs earlier Prakash run: {np.abs(prev - now.reindex(prev.index)).max():.2e}")
    cols = ["ARI all", "ARI clean", "delay (days)", "extra switches"]
    order = ["Segments, returns only (= paper)", "Segments, returns + vol", "Windows, returns only", "Windows, returns + vol"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(df.groupby("method")[cols].mean().reindex(order).to_string())
        for c in ["ARI all", "ARI clean"]:
            print(f"\n== {c} =="); print(df.pivot_table(index="method", columns="experiment", values=c).reindex(order).to_string())
        p = df.pivot_table(index=["experiment","seed"], columns="method", values="ARI all")
        print("\n== Wilcoxon on ARI all ==")
        for e, g in p.groupby(level=0):
            s = []
            for a, bb in [(order[2], order[0]), (order[3], order[1])]:
                d = g[a] - g[bb]; s.append(f"{a[:7]}-{bb[:8]} {bb.split(', ')[1][:12]}: {d.mean():+.2f} p={wilcoxon(d).pvalue:.3f} wins {(d>0).sum()}/25")
            print(e[:24].ljust(24), " | ".join(s))
