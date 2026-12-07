"""Synthetic regime experiments: diffusion map (ours) vs Prakash et al. spectral clustering vs k-means on features.

Every series has a known regime label for every day. Methods are scored by per-day ARI against the truth.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import skew, kurtosis
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.preprocessing import StandardScaler

HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)

T, WINDOW, VOL_DAYS, N_COMP, K = 2000, 60, 5, 3, 3
T_VALUES = [10, 100, 500]
N_REPS = int(os.environ.get("N_REPS", 25))

# ------------------------------------------------------------------ regime paths
# Semi-Markov cycle calm(1) -> normal(2) -> {calm, crisis(3)} ; crisis -> normal. Durations: lognormal, >= 30 days.
MEAN_DUR = {1: 250, 2: 150, 3: 70}


def regime_path(rng):
    lab, r = [], 1 if rng.random() < 0.5 else 2
    while len(lab) < T:
        d = max(30, int(rng.lognormal(np.log(MEAN_DUR[r]), 0.5)))
        lab += [r] * d
        r = 2 if r in (1, 3) else (3 if rng.random() < 0.4 else 1)
    lab = np.array(lab[:T])
    return lab


# ------------------------------------------------------------------ innovations with mean 0, variance 1
def gauss(rng, n):
    return rng.standard_normal(n)


def student(rng, n, df):
    return rng.standard_t(df, n) / np.sqrt(df / (df - 2))


# Negatively skewed: 92% N(+a, 0.8^2), 8% N(-b, 1.6^2), standardized. Skew about -1.2, excess kurtosis about 3.
_P, _S1, _S2, _B = 0.08, 0.8, 1.6, 2.5
_A = _P * _B / (1 - _P)
_MIX_SD = np.sqrt((1 - _P) * (_S1**2 + _A**2) + _P * (_S2**2 + _B**2))


def neg_skew(rng, n):
    jump = rng.random(n) < _P
    x = np.where(jump, rng.normal(-_B, _S2, n), rng.normal(_A, _S1, n))
    return x / _MIX_SD


EXPERIMENTS = {
    "1 Vol only, Gaussian": {1: (0.007, gauss), 2: (0.0125, gauss), 3: (0.030, gauss)},
    "2 Vol, GARCH + t(5)": {1: (0.007, "garch"), 2: (0.0125, "garch"), 3: (0.030, "garch")},
    "3 Shape only (same vol)": {1: (0.010, gauss), 2: (0.010, lambda r, n: student(r, n, 3)), 3: (0.010, neg_skew)},
    "4 Mixed vol + shape": {1: (0.007, gauss), 2: (0.0125, neg_skew), 3: (0.030, lambda r, n: student(r, n, 3))},
}


def simulate(spec, rng):
    lab = regime_path(rng)
    if spec[1][1] == "garch":
        # Unit-variance GARCH(1,1) with t(5) shocks, scaled by the regime's volatility:
        # volatility jumps at a regime switch and clusters within each regime
        a, b = 0.08, 0.90
        z = student(rng, T, 5)
        u, h = np.empty(T), 1.0
        for i in range(T):
            h = (1 - a - b) + (a * u[i - 1] ** 2 + b * h if i else a + b)
            u[i] = np.sqrt(h) * z[i]
        r = np.array([spec[k][0] for k in lab]) * u
    else:
        r = np.empty(T)
        for k, (sd, gen) in spec.items():
            idx = lab == k
            r[idx] = sd * gen(rng, idx.sum())
    return r, lab


# ------------------------------------------------------------------ methods
def pairwise_w1(S):
    D = np.empty((len(S), len(S)))
    for i, s in enumerate(S):
        D[i] = np.abs(S - s).mean(1)
    return D


def self_tuning(D):
    k = int(np.ceil(np.sqrt(len(D))))
    s = np.sort(D, 1)[:, k]
    return np.exp(-D**2 / np.outer(s, s))


def diffusion(win_ret):
    """User's method: W1 on sorted window returns and on sorted 5-day vols, product affinity, diffusion map."""
    vol = np.lib.stride_tricks.sliding_window_view(win_ret, VOL_DAYS, axis=1).std(-1, ddof=1)
    A = self_tuning(pairwise_w1(np.sort(win_ret, 1))) * self_tuning(pairwise_w1(np.sort(vol, 1)))
    deg = A.sum(1)
    lam, vec = np.linalg.eigh(A / np.sqrt(np.outer(deg, deg)))
    o = np.argsort(lam)[::-1]
    lam, phi = lam[o], vec[:, o] / np.sqrt(deg / deg.sum())[:, None]
    return {t: KMeans(K, n_init=20, random_state=0).fit_predict(lam[1:N_COMP + 1] ** t * phi[:, 1:N_COMP + 1])
            for t in T_VALUES}


def kmeans_feats(win_ret, with_shape):
    f = [win_ret.std(1, ddof=1)] + ([skew(win_ret, axis=1), kurtosis(win_ret, axis=1)] if with_shape else [])
    return KMeans(K, n_init=20, random_state=0).fit_predict(StandardScaler().fit_transform(np.c_[tuple(f)]))


def run_one(exp, seed):
    import prakash_lib as pl
    rng = np.random.default_rng(seed)
    r, truth = simulate(EXPERIMENTS[exp], rng)
    # Window ending on day i holds returns i-58..i (59 returns, as in the user's 60-price windows)
    win = np.lib.stride_tricks.sliding_window_view(r, WINDOW - 1)
    ends = np.arange(WINDOW - 2, T)
    labels = {}
    for t, l in diffusion(win).items():
        labels[f"Diffusion t={t}"] = l
    ret = pd.Series(r)
    pt = pl.prakash(ret, k=K)
    pe = pl.prakash(ret)
    labels["Prakash spectral (true k)"] = pt["labels"].to_numpy()[ends]
    labels["Prakash spectral (eigengap k)"] = pe["labels"].to_numpy()[ends]
    labels["k-means vol+skew+kurt"] = kmeans_feats(win, True)
    labels["k-means vol only"] = kmeans_feats(win, False)

    tr = truth[ends]
    # "Clean" days: the whole window lies inside one regime, so window methods are not penalized for lag
    change = np.r_[0, np.flatnonzero(np.diff(truth)) + 1]
    last_change = change[np.searchsorted(change, ends, side="right") - 1]
    clean = ends - last_change >= WINDOW - 2
    out = []
    for n, l in labels.items():
        out.append({"experiment": exp, "seed": seed, "method": n, "ARI all days": ari(tr, l),
                    "ARI clean days": ari(tr[clean], np.asarray(l)[clean])})
    out.append({"experiment": exp, "seed": seed, "method": "_meta", "segments found": len(pt["lens"]),
                "eigengap k": pe["k_e"], "true regimes present": len(np.unique(truth)),
                "true switches": int((np.diff(truth) != 0).sum()), "clean share": clean.mean()})
    return out


if __name__ == "__main__":
    t0 = time.time()
    jobs = [(e, 1000 * i + s) for i, e in enumerate(EXPERIMENTS) for s in range(N_REPS)]
    res = Parallel(n_jobs=6, verbose=5)(delayed(run_one)(e, s) for e, s in jobs)
    df = pd.DataFrame([row for rows in res for row in rows])
    df.to_csv(f"{HERE}/synth_results.csv", index=False)
    meta = df[df.method == "_meta"].groupby("experiment")[["segments found", "eigengap k", "true switches", "clean share"]].mean()
    res_df = df[df.method != "_meta"]
    summary = res_df.groupby(["experiment", "method"])[["ARI all days", "ARI clean days"]].agg(["mean", "std"])
    print(f"\nfinished in {time.time() - t0:.0f}s, {N_REPS} series per experiment\n")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(meta.to_string())
        print()
        print(summary.to_string())
