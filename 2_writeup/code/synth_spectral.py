"""Ablation: same windows, weighting, W1 and affinity as our method; only the embedding differs.

Diffusion map (ours): top nontrivial eigenvectors of P = D^-1 A, scaled by lambda^t, then k-means.
Spectral (Ng-Jordan-Weiss): k smallest eigenvectors of L_sym = I - D^-1/2 A D^-1/2, rows normalized, then k-means.
"""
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

T_DIFF = 100


def both_embeddings(win, h):
    vol = np.lib.stride_tricks.sliding_window_view(win, S.VOL_DAYS, axis=1).std(-1, ddof=1)
    A = S.self_tuning(S.pairwise_w1(weighted_quantiles(win, h))) * S.self_tuning(S.pairwise_w1(weighted_quantiles(vol, h)))
    deg = A.sum(1)
    lam, vec = np.linalg.eigh(A / np.sqrt(np.outer(deg, deg)))      # eigenvalues of D^-1/2 A D^-1/2 = 1 - eig(L_sym)
    o = np.argsort(lam)[::-1]
    lam, vec = lam[o], vec[:, o]
    phi = vec / np.sqrt(deg / deg.sum())[:, None]
    diff = KMeans(S.K, n_init=20, random_state=0).fit_predict(lam[1:S.N_COMP + 1] ** T_DIFF * phi[:, 1:S.N_COMP + 1])
    U = vec[:, :S.K]                                                 # k smallest eigenvalues of L_sym
    U = U / np.linalg.norm(U, axis=1, keepdims=True)
    spec = KMeans(S.K, n_init=20, random_state=0).fit_predict(U)
    return diff, spec


def run(exp, seed):
    r, truth = S.simulate(S.EXPERIMENTS[exp], np.random.default_rng(seed))
    win = np.lib.stride_tricks.sliding_window_view(r, S.WINDOW - 1)
    ends = np.arange(S.WINDOW - 2, S.T)
    out = []
    for h, tag in [(45.1, "h=45"), (np.inf, "h=inf")]:
        d, s = both_embeddings(win, h)
        out.append({"experiment": exp, "seed": seed, "method": f"Diffusion map, {tag}", **scores(truth, ends, d)})
        out.append({"experiment": exp, "seed": seed, "method": f"Spectral (NJW), {tag}", **scores(truth, ends, s)})
    return out


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(e, 1000 * i + s) for i, e in enumerate(S.EXPERIMENTS) for s in range(25)]
    df = pd.DataFrame([x for rr in Parallel(n_jobs=6)(delayed(run)(e, s) for e, s in jobs) for x in rr])
    df.to_csv(f"{HERE}/synth_spectral.csv", index=False)
    # Sanity check: our diffusion labels here should reproduce synth_all.csv exactly
    prev = pd.read_csv(f"{HERE}/synth_all.csv")
    chk = prev[prev.method == "Diffusion, h=45 (ours, weighted)"].set_index(["experiment", "seed"])["ARI all"]
    now = df[df.method == "Diffusion map, h=45"].set_index(["experiment", "seed"])["ARI all"]
    print(f"finished in {time.time() - t0:.0f}s; max |diff| vs previous run: {np.abs(chk - now.reindex(chk.index)).max():.2e}\n")
    cols = ["ARI all", "ARI clean", "delay (days)", "extra switches"]
    order = ["Diffusion map, h=45", "Spectral (NJW), h=45", "Diffusion map, h=inf", "Spectral (NJW), h=inf"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print("===== OVERALL =====")
        print(df.groupby("method")[cols].mean().reindex(order).to_string())
        for c in cols:
            print(f"\n===== {c} =====")
            print(df.pivot_table(index="method", columns="experiment", values=c).reindex(order).to_string())
        p = df.pivot_table(index=["experiment", "seed"], columns="method", values="ARI all")
        q = df.pivot_table(index=["experiment", "seed"], columns="method", values="ARI clean")
        print("\n===== paired Wilcoxon, diffusion minus spectral =====")
        for e in p.index.get_level_values(0).unique():
            row = []
            for tag in ["h=45", "h=inf"]:
                for name, tab in [("all", p), ("clean", q)]:
                    d = tab.loc[e, f"Diffusion map, {tag}"] - tab.loc[e, f"Spectral (NJW), {tag}"]
                    row.append(f"{tag} {name}: {d.mean():+.2f} (p={wilcoxon(d).pvalue:.3f}, wins {(d > 0).sum()}/25)")
            print(e[:26].ljust(26), " | ".join(row))
