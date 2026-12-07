"""Fully out-of-sample versions of every method on the synthetic benchmark.

Each series (2,000 days) is split chronologically: days 0-999 train, days 1000-1999 test. Every `fit_*` function
receives only `r[:TRAIN]`. Test labels come from frozen models: a test day's label uses returns up to and including
that day (its 59-return window may reach back into the training days, which is past data, not test data).

Reused project code (copied into lib/): synth.py (series, windows, W1, self-tuning affinity, k-means features),
tune_h.py (weighted quantiles, the delay cap), prakash_lib.py + mood.py (Mood CPM and spectral clustering).
"""
import os, sys
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(v, "1")
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import skew, kurtosis, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/lib")
import synth as S
from tune_h import weighted_quantiles, CAP
import prakash_lib as pl

TRAIN = 1000
W = S.WINDOW - 1                                   # 59 returns per window, as in the project
TR_ENDS = np.arange(W - 1, TRAIN)                  # training windows: end on days 58..999, lie inside the training days
TE_ENDS = np.arange(TRAIN, S.T)                    # test days 1000..1999: identical for every method
H, ALPHA, T_VALUES = 45.1, 0.8, (100, 500)
EXPS = list(S.EXPERIMENTS)
HELDOUT = [(e, 1000 * i + s) for i, e in enumerate(EXPS) for s in range(25)]        # project's held-out seeds
TUNING = [(e, 1000 * i + 500 + s) for i, e in enumerate(EXPS) for s in range(10)]   # project's tuning seeds
N_GRID = list(range(20, 31))                      # published range ("4 to 6 trading weeks")
N_GRID_EXT = [35, 40, 45, 50, 55, 59]             # sensitivity only: beyond the published range


def simulate(exp, seed):
    return S.simulate(S.EXPERIMENTS[exp], np.random.default_rng(seed))


def windows(r, ends):
    """Window ending on day e holds returns e-58..e; raises if a window would need days r does not contain."""
    assert ends.min() >= W - 1 and ends.max() < len(r)
    return np.stack([r[e - W + 1:e + 1] for e in ends])


def cross_w1(A, B):
    """W1 between quantile functions on a common grid: rows of A vs rows of B."""
    out = np.empty((len(A), len(B)))
    for i, a in enumerate(A):
        out[i] = np.abs(B - a).mean(1)
    return out


def features(win):
    vol = np.lib.stride_tricks.sliding_window_view(win, S.VOL_DAYS, axis=1).std(-1, ddof=1)
    return weighted_quantiles(win, H), weighted_quantiles(vol, H)


# ------------------------------------------------------------------ ours: weighted diffusion map + Nyström
def fit_diffusion(r_train, ends):
    Qr, Qv = features(windows(r_train, ends))
    Dr, Dv = cross_w1(Qr, Qr), cross_w1(Qv, Qv)
    K = int(np.ceil(np.sqrt(len(ends))))
    sr, sv = np.sort(Dr, 1)[:, K], np.sort(Dv, 1)[:, K]          # self-tuning scales, as S.self_tuning
    A = np.exp(-Dr**2 / np.outer(sr, sr)) ** (2 * ALPHA) * np.exp(-Dv**2 / np.outer(sv, sv)) ** (2 * (1 - ALPHA)) + 1e-300
    deg = A.sum(1)
    lam, vec = np.linalg.eigh(A / np.sqrt(np.outer(deg, deg)))
    o = np.argsort(lam)[::-1]
    lam, phi = lam[o], vec[:, o] / np.sqrt(deg / deg.sum())[:, None]
    lam, phi = lam[1:S.N_COMP + 1], phi[:, 1:S.N_COMP + 1]
    km = {t: KMeans(S.K, n_init=20, random_state=0).fit(lam ** t * phi) for t in T_VALUES}
    return dict(Qr=Qr, Qv=Qv, K=K, sr=sr, sv=sv, A=A, lam=lam, phi=phi, km=km,
                train_labels={t: km[t].labels_ for t in T_VALUES})


def predict_diffusion(m, r, ends, t):
    """Nyström: phi(x) = (1/lambda) sum_j p(x, j) phi(j); then the frozen k-means centroids."""
    Qr, Qv = features(windows(r, ends))
    Dr, Dv = cross_w1(Qr, m["Qr"]), cross_w1(Qv, m["Qv"])
    nr, nv = np.sort(Dr, 1)[:, m["K"] - 1], np.sort(Dv, 1)[:, m["K"] - 1]   # no self-distance for a new point
    A = np.exp(-Dr**2 / np.outer(nr, m["sr"])) ** (2 * ALPHA) * np.exp(-Dv**2 / np.outer(nv, m["sv"])) ** (2 * (1 - ALPHA)) + 1e-300
    phi = (A / A.sum(1, keepdims=True)) @ m["phi"] / m["lam"]
    return m["km"][t].predict(m["lam"] ** t * phi)


# ------------------------------------------------------------------ Prakash et al. Section 4
def fit_prakash(r_train, k):
    fit = pl.prakash(pd.Series(r_train), k=k)
    b = [0, *fit["cps"], len(r_train)]                             # index is 0..len-1, so cps are positions
    segs = [r_train[a:z] for a, z in zip(b[:-1], b[1:])]
    return dict(segs=segs, seg_labels=np.asarray(fit["seg_labels"]), k_used=int(fit["k"]), k_e=int(fit["k_e"]),
                n_segs=len(segs), day_labels=fit["labels"].to_numpy())


def predict_prakash(m, r, ends, n):
    """Label day e with the cluster of the training segment nearest (W1) to the last n returns through e."""
    out = np.empty(len(ends), int)
    for i, e in enumerate(ends):
        w = r[e - n + 1:e + 1]
        out[i] = m["seg_labels"][np.argmin([wasserstein_distance(w, s) for s in m["segs"]])]
    return out


# ------------------------------------------------------------------ k-means baselines
def kmeans_feats(win, with_shape):
    f = [win.std(1, ddof=1)] + ([skew(win, axis=1), kurtosis(win, axis=1)] if with_shape else [])
    return np.c_[tuple(f)]


def fit_kmeans(r_train, ends, with_shape):
    X = kmeans_feats(windows(r_train, ends), with_shape)
    sc = StandardScaler().fit(X)
    km = KMeans(S.K, n_init=20, random_state=0).fit(sc.transform(X))
    return dict(scaler=sc, km=km, train_labels=km.labels_)


def predict_kmeans(m, r, ends, with_shape):
    return m["km"].predict(m["scaler"].transform(kmeans_feats(windows(r, ends), with_shape)))


# ------------------------------------------------------------------ evaluation
def train_mapping(train_pred, train_truth):
    """Cluster -> regime by Hungarian matching on TRAINING labels only; frozen before testing. -1 = unmatched."""
    C = pd.crosstab(np.asarray(train_pred), np.asarray(train_truth))
    rows, cols = linear_sum_assignment(-C.to_numpy())
    return {int(C.index[a]): int(C.columns[b]) for a, b in zip(rows, cols)}


def score(truth, ends, lab, mapping):
    """Project's four measures (tune_h.scores) on the given days, with the frozen training mapping for delay."""
    tr = truth[ends]
    lab = np.asarray(lab)
    change = np.r_[0, np.flatnonzero(np.diff(truth)) + 1]
    last = change[np.searchsorted(change, ends, side="right") - 1]
    clean = ends - last >= S.WINDOW - 2
    mapped = np.array([mapping.get(int(x), -1) for x in lab])
    delays = []
    for c in change[1:]:
        if c < ends[0]:
            continue
        p = np.searchsorted(ends, c)
        nxt = change[change > c]
        stop = min(np.searchsorted(ends, nxt[0]) if len(nxt) else len(ends), p + CAP)
        hit = np.flatnonzero(mapped[p:stop] == truth[c])
        delays.append(hit[0] if len(hit) else min(CAP, stop - p))
    return {"ARI all": ari(tr, lab), "ARI clean": ari(tr[clean], lab[clean]) if clean.any() else np.nan,
            "delay (days)": np.mean(delays) if delays else np.nan,
            "extra switches": int((np.diff(lab) != 0).sum()) - int((np.diff(tr) != 0).sum()),
            "test changes": len(delays), "clean test days": int(clean.sum())}


METHODS = ["Ours, t = 100", "Ours, t = 500", "Prakash et al. (k = 3)", "Prakash et al. (eigengap k)",
           "k-means, volatility", "k-means, vol + skew + kurtosis", "Prakash et al. (k = 3, extended n)"]


def fit_all(r_train, n_k3, n_eg, n_ext):
    """Every model, fitted from the training returns alone (no truth, no test days)."""
    assert len(r_train) == TRAIN
    return {"diffusion": fit_diffusion(r_train, TR_ENDS), "prakash3": fit_prakash(r_train, 3),
            "prakash_eg": fit_prakash(r_train, None), "km_vol": fit_kmeans(r_train, TR_ENDS, False),
            "km_vsk": fit_kmeans(r_train, TR_ENDS, True), "n_k3": n_k3, "n_eg": n_eg, "n_ext": n_ext}


def fit_series(r_full, n_k3, n_eg, n_ext):
    """Entry point used by the benchmark: takes the whole 2,000-day series and fits on its training part only."""
    return fit_all(np.asarray(r_full)[:TRAIN].copy(), n_k3, n_eg, n_ext)


def train_labels(models):
    d = models["diffusion"]["train_labels"]
    return {METHODS[0]: d[100], METHODS[1]: d[500],
            METHODS[2]: models["prakash3"]["day_labels"][TR_ENDS], METHODS[3]: models["prakash_eg"]["day_labels"][TR_ENDS],
            METHODS[4]: models["km_vol"]["train_labels"], METHODS[5]: models["km_vsk"]["train_labels"],
            METHODS[6]: models["prakash3"]["day_labels"][TR_ENDS]}


def predict_all(models, r, ends):
    d = models["diffusion"]
    return {METHODS[0]: predict_diffusion(d, r, ends, 100), METHODS[1]: predict_diffusion(d, r, ends, 500),
            METHODS[2]: predict_prakash(models["prakash3"], r, ends, models["n_k3"]),
            METHODS[3]: predict_prakash(models["prakash_eg"], r, ends, models["n_eg"]),
            METHODS[4]: predict_kmeans(models["km_vol"], r, ends, False),
            METHODS[5]: predict_kmeans(models["km_vsk"], r, ends, True),
            METHODS[6]: predict_prakash(models["prakash3"], r, ends, models["n_ext"])}


def diversity(truth):
    tr, te = truth[:TRAIN], truth[TRAIN:]
    return {"train regimes": len(np.unique(tr)), "test regimes": len(np.unique(te)),
            "train days per regime": "/".join(str((tr == c).sum()) for c in (1, 2, 3)),
            "test days per regime": "/".join(str((te == c).sum()) for c in (1, 2, 3)),
            "min train days in a regime": int(min((tr == c).sum() for c in (1, 2, 3)))}


def run_series(exp, seed, n_k3, n_eg, n_ext, keep=False):
    r, truth = simulate(exp, seed)
    models = fit_series(r, n_k3, n_eg, n_ext)                     # <- the only fitting step
    trl = train_labels(models)
    maps = {m: train_mapping(trl[m], truth[TR_ENDS]) for m in METHODS}   # training truth only
    preds = predict_all(models, r, TE_ENDS)
    rows = [{"experiment": exp, "seed": seed, "method": m, **score(truth, TE_ENDS, preds[m], maps[m]),
             "Prakash segments": models["prakash3"]["n_segs"], "Prakash eigengap k": models["prakash_eg"]["k_used"]}
            for m in METHODS]
    meta = {"experiment": exp, "seed": seed, **diversity(truth), "Prakash train segments": models["prakash3"]["n_segs"],
            "Prakash eigengap k": models["prakash_eg"]["k_used"]}
    if keep:
        return rows, meta, dict(r=r, truth=truth, preds=preds, maps=maps)
    return rows, meta
