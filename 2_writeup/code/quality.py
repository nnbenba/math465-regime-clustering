"""Clustering quality and stability: Prakash spectral vs diffusion map vs k-means (vol, skew, kurt)."""
import runpy
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
c = runpy.run_path(f"{HERE}/compare3.py")
g, close, windows, returns = c["g"], c["close"], c["windows"], c["returns"]
pk = c["prakash"].__globals__                 # live globals of compare3, so thresholds can be swapped
days = windows.index
methods = {
    "Prakash spectral (k=3)": c["full3"]["labels"].loc[days],
    "Prakash spectral (eigengap, k=4)": c["full"]["labels"].loc[days],
    "Diffusion map t=100": g["cluster_labels"][100],
    "Diffusion map t=10": g["cluster_labels"][10],
    "k-means vol+skew+kurt": c["vsk"],
}

# ------------------------------------------------ quality in window space (each day = its trailing 60-day window)
w1_ret, w1_vol = g["w1_returns"].to_numpy(), g["w1_vol"].to_numpy()
w1_ret_n, w1_vol_n = w1_ret / np.median(w1_ret), w1_vol / np.median(w1_vol)
w1_both = w1_ret_n + w1_vol_n                    # returns and volatility weighted equally


def within_between(D, labels):
    l = labels.to_numpy()
    same = l[:, None] == l[None, :]
    off = ~np.eye(len(l), dtype=bool)
    return D[same & off].mean(), D[~same].mean()


# MMD with a Gaussian kernel (median-heuristic bandwidth) on a fixed random subsample of windows
rng = np.random.default_rng(0)
sub = np.sort(rng.choice(len(days), 600, replace=False))
X = g["window_returns"][sub]                     # (600, 59)
bw = np.median(np.abs(X[:, :, None] - X[:, None, :]))
kxx = np.array([np.exp(-((x[:, None] - x[None, :]) ** 2) / (2 * bw**2)) for x in X])
self_term = (kxx.sum((1, 2)) - 59) / (59 * 58)   # unbiased within-sample term
mmd = np.empty((len(X), len(X)))
for i, x in enumerate(X):
    cross = np.exp(-((x[None, :, None] - X[:, None, :]) ** 2) / (2 * bw**2)).mean((1, 2))
    mmd[i] = self_term[i] + self_term - 2 * cross
mmd = np.sqrt(np.maximum(mmd, 0))

log_abs = np.log(np.abs(returns.loc[days]) + 1e-6)


def eta2(y, labels):
    # Share of variance in y explained by the regime labels (one-way ANOVA R^2)
    return 1 - y.groupby(labels).transform(lambda s: s - s.mean()).pow(2).sum() / (y - y.mean()).pow(2).sum()


rows = {}
for n, l in methods.items():
    wr, br = within_between(w1_ret, l)
    wv, bv = within_between(w1_vol, l)
    wm, bm = within_between(mmd, l.iloc[sub])
    rows[n] = {
        "k": l.nunique(),
        "silhouette W1 returns": silhouette_score(w1_ret, l, metric="precomputed"),
        "silhouette W1 vol": silhouette_score(w1_vol, l, metric="precomputed"),
        "silhouette W1 both": silhouette_score(w1_both, l, metric="precomputed"),
        "between/within W1 returns": br / wr,
        "between/within W1 vol": bv / wv,
        "between/within MMD": bm / wm,
        "within-cluster MMD": wm,
        "eta2 log|daily return|": eta2(log_abs, l),
        "switches": int((l != l.shift()).sum() - 1),
        "mean regime spell (days)": len(l) / ((l != l.shift()).sum()),
    }
quality = pd.DataFrame(rows).T

# ------------------------------------------------ stability
# (a) same method rerun on 2008-2020 only, compared on the shared days
late = days[days >= "2008-01-01"]
p3_late = c["prakash"](returns.loc["2008":], k=3)["labels"]
pe_late = c["prakash"](returns.loc["2008":])
diff_late = g["diffusion_clusters"](windows.loc["2008":])["labels"]


def vsk_labels(win):
    r = np.diff(np.log(win.to_numpy()), axis=1)
    f = np.c_[r.std(1, ddof=1), skew(r, axis=1), kurtosis(r, axis=1)]
    return pd.Series(KMeans(3, n_init=20, random_state=0).fit_predict(StandardScaler().fit_transform(f)), index=win.index)


vsk_late = vsk_labels(windows.loc["2008":])
period = {
    "Prakash spectral (k=3)": ari(methods["Prakash spectral (k=3)"].loc[late], p3_late.loc[late]),
    "Prakash spectral (eigengap, k=4)": ari(methods["Prakash spectral (eigengap, k=4)"].loc[late], pe_late["labels"].loc[late]),
    "Diffusion map t=100": ari(methods["Diffusion map t=100"].loc[late], diff_late[100].loc[late]),
    "Diffusion map t=10": ari(methods["Diffusion map t=10"].loc[late], diff_late[10].loc[late]),
    "k-means vol+skew+kurt": ari(methods["k-means vol+skew+kurt"].loc[late], vsk_late.loc[late]),
}
print("eigengap k on 2008-2020:", pe_late["k_e"])

# (b) main tuning parameter: window length 40 / 90 vs 60 for windowed methods; ARL0 1,000 vs 10,000 for Prakash
param = {}
for L in [40, 90]:
    wL = pd.DataFrame(np.lib.stride_tricks.sliding_window_view(close.to_numpy(), L), index=close.index[L - 1:])
    common = days.intersection(wL.index)
    dL = g["diffusion_clusters"](wL)["labels"]
    vL = vsk_labels(wL)
    for n, lab in [("Diffusion map t=100", dL[100]), ("Diffusion map t=10", dL[10]), ("k-means vol+skew+kurt", vL)]:
        param.setdefault(n, {})[f"window {L}"] = ari(methods[n].loc[common], lab.loc[common])
pk["thr"] = pk["thr"][:, [0, 2, 2]]              # column 2 = simulated thresholds for ARL0 = 1,000
p3_arl = c["prakash"](returns, k=3)
pe_arl = c["prakash"](returns)
print("ARL0=1000: segments", len(p3_arl["lens"]), "eigengap k", pe_arl["k_e"])
param["Prakash spectral (k=3)"] = {"ARL0 1,000": ari(methods["Prakash spectral (k=3)"], p3_arl["labels"].loc[days])}
param["Prakash spectral (eigengap, k=4)"] = {"ARL0 1,000": ari(methods["Prakash spectral (eigengap, k=4)"], pe_arl["labels"].loc[days])}

quality["ARI vs rerun on 2008-2020"] = pd.Series(period)
quality["ARI vs window 40"] = pd.Series({n: v.get("window 40") for n, v in param.items()})
quality["ARI vs window 90"] = pd.Series({n: v.get("window 90") for n, v in param.items()})
quality["ARI vs ARL0 1,000"] = pd.Series({n: v.get("ARL0 1,000") for n, v in param.items()})

print("\n===== QUALITY =====")
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
    print(quality.T.to_string())
quality.to_csv(f"{HERE}/quality.csv")
