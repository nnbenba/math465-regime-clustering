"""Tune diffusion time t on a chronological train / validation / test split, then evaluate on test.

Train: windows ending 2007-2014. Validation: 2015-2017. Test: 2018-2020.
The diffusion map is fit on training windows only; later windows are embedded with the Nystrom extension
and assigned to the nearest training k-means centroid, so every label is out-of-sample and real-time.
"""
import runpy, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
from scipy.stats import skew, kurtosis, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
from sklearn.preprocessing import StandardScaler

HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)

_df = pd.read_csv("/Users/nesimbenba/sp500_daily_2007_2020.csv", index_col="date", parse_dates=True)
_df.columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
yf.download = lambda *a, **k: _df
plt.show = lambda *a, **k: None
g = runpy.run_path("/Users/nesimbenba/math465proj.py")
close, windows = g["close"], g["windows"]
W_RET, W_VOL = g["window_returns"], g["window_vol"]
S_R, S_V = np.sort(W_RET, 1), np.sort(W_VOL, 1)
days = windows.index
returns = np.log(close).diff().dropna()

TRAIN_END, VAL_END = "2014-12-31", "2017-12-31"
tr = np.flatnonzero(days <= TRAIN_END)
va = np.flatnonzero((days > TRAIN_END) & (days <= VAL_END))
te = np.flatnonzero(days > VAL_END)
T_GRID = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
N_COMP, N_CLUST, H = 3, 3, 20
print(f"train {len(tr)} windows ({days[tr[0]].date()} to {days[tr[-1]].date()}), "
      f"val {len(va)}, test {len(te)} ({days[te[0]].date()} to {days[te[-1]].date()})")


def cross_w1(A, B):
    out = np.empty((len(A), len(B)))
    for i, a in enumerate(A):
        out[i] = np.abs(B - a).mean(1)
    return out


def fit(idx):
    """User's diffusion map (self-tuning affinity, K = ceil(sqrt(m)), product of returns and vol kernels)."""
    Dr, Dv = cross_w1(S_R[idx], S_R[idx]), cross_w1(S_V[idx], S_V[idx])
    K = int(np.ceil(np.sqrt(len(idx))))
    sr, sv = np.sort(Dr, 1)[:, K], np.sort(Dv, 1)[:, K]
    A = np.exp(-Dr**2 / np.outer(sr, sr)) * np.exp(-Dv**2 / np.outer(sv, sv))
    deg = A.sum(1)
    lam, vec = np.linalg.eigh(A / np.sqrt(np.outer(deg, deg)))
    o = np.argsort(lam)[::-1]
    lam, phi = lam[o], vec[:, o] / np.sqrt(deg / deg.sum())[:, None]
    return dict(idx=idx, K=K, sr=sr, sv=sv, lam=lam[1:N_COMP + 1], phi=phi[:, 1:N_COMP + 1])


def nystrom(m, new):
    """phi(x) = (1/lambda) sum_j p(x, j) phi(j), with p the extended transition kernel."""
    Dr, Dv = cross_w1(S_R[new], S_R[m["idx"]]), cross_w1(S_V[new], S_V[m["idx"]])
    nr, nv = np.sort(Dr, 1)[:, m["K"] - 1], np.sort(Dv, 1)[:, m["K"] - 1]   # no self-distance for a new point
    A = np.exp(-Dr**2 / np.outer(nr, m["sr"])) * np.exp(-Dv**2 / np.outer(nv, m["sv"]))
    return (A / A.sum(1, keepdims=True)) @ m["phi"] / m["lam"]


def labels_for(m, new_phi, t):
    """k-means on the training embedding, then nearest-centroid assignment; clusters ranked by training vol."""
    emb_tr = m["lam"] ** t * m["phi"]
    km = KMeans(N_CLUST, n_init=20, random_state=0).fit(emb_tr)
    vol_tr = W_RET[m["idx"]].std(1)
    rank = pd.Series(vol_tr).groupby(km.labels_).mean().sort_values().index
    remap = {o: n for n, o in enumerate(rank, 1)}
    return np.vectorize(remap.get)(km.predict(m["lam"] ** t * new_phi))


# Evaluation tools ---------------------------------------------------------------------------------------
med_r, med_v = None, None


def silhouette_on(idx, lab):
    if len(np.unique(lab)) < 2:
        return np.nan
    D = cross_w1(S_R[idx], S_R[idx]) / med_r + cross_w1(S_V[idx], S_V[idx]) / med_v
    return silhouette_score(D, lab, metric="precomputed")


# Forward realized volatility over the next H days (target is never used for fitting)
fwd_vol = np.log(returns[::-1].rolling(H).std()[::-1].shift(-1))


def fwd_eta2(idx, lab, period_end):
    d = days[idx]
    keep = (d <= returns.loc[:period_end].index[-H - 1]) & fwd_vol.reindex(d).notna().to_numpy()
    y = fwd_vol.reindex(d[keep]).to_numpy()
    l = np.asarray(lab)[keep]
    resid = sum(((y[l == c] - y[l == c].mean()) ** 2).sum() for c in np.unique(l))
    return 1 - resid / ((y - y.mean()) ** 2).sum()


# ---------------------------------------------------------------------------------------- validation
# Walk-forward folds: fold 1 validates on a stressed period (Aug 2011), fold 2 on a calm one
FOLDS = [("2010-12-31", "2012-12-31"), (TRAIN_END, VAL_END)]
crit = ["val silhouette", "val fwd-vol eta2", "val stability (ARI)"]
rng = np.random.default_rng(0)
fold_tables = []
for f_tr_end, f_va_end in FOLDS:
    f_tr = np.flatnonzero(days <= f_tr_end)
    f_va = np.flatnonzero((days > f_tr_end) & (days <= f_va_end))
    m_f = fit(f_tr)
    med_r, med_v = np.median(cross_w1(S_R[f_tr], S_R[f_tr])), np.median(cross_w1(S_V[f_tr], S_V[f_tr]))
    phi_f = nystrom(m_f, f_va)
    subs = [np.sort(rng.choice(f_tr, int(0.8 * len(f_tr)), replace=False)) for _ in range(3)]
    sub_models = [fit(s) for s in subs]
    sub_phi = [nystrom(s, f_va) for s in sub_models]
    rows = []
    for t in T_GRID:
        lab = labels_for(m_f, phi_f, t)
        stab = np.mean([ari(lab, labels_for(sm, sp, t)) for sm, sp in zip(sub_models, sub_phi)])
        rows.append({"t": t, "val silhouette": silhouette_on(f_va, lab), "val fwd-vol eta2": fwd_eta2(f_va, lab, f_va_end),
                     "val stability (ARI)": stab, "val regime sizes": "/".join(map(str, np.bincount(lab, minlength=4)[1:]))})
    tab = pd.DataFrame(rows).set_index("t")
    print(f"\n===== FOLD: train to {f_tr_end}, validate {f_tr_end[:4]}+1 to {f_va_end[:4]} "
          f"({len(f_tr)} train / {len(f_va)} val windows) =====")
    print("train eigenvalues of P:", np.r_[1, m_f["lam"]].round(4))
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(tab.to_string())
    fold_tables.append(tab)

val = sum(t[crit] for t in fold_tables) / len(fold_tables)
val["mean rank"] = val[crit].rank(ascending=False).mean(1)
best_t = int(val.sort_values(["mean rank", "val silhouette"], ascending=[True, False]).index[0])
print("\n===== VALIDATION, averaged over folds =====")
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print(val.to_string())
print("chosen t:", best_t)
med_r, med_v = np.median(cross_w1(S_R[np.r_[tr, va]], S_R[np.r_[tr, va]])), np.median(cross_w1(S_V[np.r_[tr, va]], S_V[np.r_[tr, va]]))

# ---------------------------------------------------------------------------------------- test
trva = np.r_[tr, va]
m_tv = fit(trva)
phi_te = nystrom(m_tv, te)
test_labels = {f"Diffusion t={t}" + (" (tuned)" if t == best_t else ""): labels_for(m_tv, phi_te, t)
               for t in sorted({best_t, 10, 100})}


def kmeans_feats(idx, kind):
    r = W_RET[idx]
    cols = [r.std(1, ddof=1)] + ([skew(r, axis=1), kurtosis(r, axis=1)] if kind == "vsk" else [])
    return np.c_[tuple(cols)]


for kind, name in [("vsk", "k-means vol+skew+kurt"), ("vol", "k-means vol only")]:
    sc = StandardScaler().fit(kmeans_feats(trva, kind))
    km = KMeans(N_CLUST, n_init=20, random_state=0).fit(sc.transform(kmeans_feats(trva, kind)))
    rank = pd.Series(W_RET[trva].std(1)).groupby(km.labels_).mean().sort_values().index
    remap = {o: n for n, o in enumerate(rank, 1)}
    test_labels[name] = np.vectorize(remap.get)(km.predict(sc.transform(kmeans_feats(te, kind))))

# Prakash et al.: clusters learned from 2007-2017 segments; CPM restarted on 2018-2020, and each test segment
# joins the training cluster with the smallest mean W1 distance (their Section 4 matching idea)
c3 = runpy.run_path(f"{HERE}/compare3.py", run_name="not_main") if False else None
pg = {}
exec(open(f"{HERE}/compare3.py").read().split("# ---------------------------------------------------------------- Prakash et al.")[1]
     .split("returns = np.log(close)")[0], {**globals(), "np": np, "pd": pd}, pg)
fit_p = pg["prakash"](returns.loc[:VAL_END], k=3)
x_tv = returns.loc[:VAL_END].to_numpy()
b = [0, *[returns.index.get_loc(c) for c in fit_p["cps"]], len(x_tv)]
tv_segs = [x_tv[a:z] for a, z in zip(b[:-1], b[1:])]
ret_te = returns.loc["2018-01-01":]
cps_te = pg["cpm_mood"](ret_te.to_numpy())
bt = [0, *cps_te, len(ret_te)]
seg_vol = pd.Series([s.std() for s in tv_segs]).groupby(fit_p["seg_labels"]).mean().sort_values().index
remap = {o: n for n, o in enumerate(seg_vol, 1)}
p_lab = np.empty(len(ret_te), int)
for a, z in zip(bt[:-1], bt[1:]):
    seg = ret_te.to_numpy()[a:z]
    dist = pd.Series([wasserstein_distance(seg, s) for s in tv_segs]).groupby(fit_p["seg_labels"]).mean()
    p_lab[a:z] = remap[dist.idxmin()]
test_labels["Prakash spectral (k=3, hindsight within segment)"] = pd.Series(p_lab, index=ret_te.index).reindex(days[te]).to_numpy()
print("\nPrakash test change points:", [ret_te.index[c].strftime("%Y-%m-%d") for c in cps_te])

events = {"Feb 2018": ("2018-02-02", "2018-03-31"), "Q4 2018": ("2018-10-10", "2018-12-31"), "COVID": ("2020-02-21", "2020-04-30")}
rows = []
for n, lab in test_labels.items():
    s = pd.Series(lab, index=days[te])
    rows.append({
        "method": n,
        "test silhouette": silhouette_on(te, lab),
        "test fwd-vol eta2": fwd_eta2(te, lab, "2020-12-31"),
        "days per regime": "/".join(str((s == c).sum()) for c in range(1, N_CLUST + 1)),
        "switches": int((s != s.shift()).sum() - 1),
        **{f"{e} top": f"{(s.loc[a:z] == 3).mean():.0%}" for e, (a, z) in events.items()},
        **{f"{e} top 2": f"{(s.loc[a:z] >= 2).mean():.0%}" for e, (a, z) in events.items()},
        "COVID first top day": s.loc["2020-02-20":][s.loc["2020-02-20":] == 3].index.min(),
    })
test = pd.DataFrame(rows).set_index("method")
print("\n===== TEST (fit on 2007-2017, scored on 2018-2020) =====")
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
    print(test.T.to_string())
val.to_csv(f"{HERE}/tune_val.csv")
test.to_csv(f"{HERE}/tune_test.csv")

# Figure: validation curves and test labels
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), facecolor="#fcfcfb")
for ax, col in zip(axes, crit):
    g["style_axis"](ax)
    ax.plot(val.index, val[col], color="#2a78d6", marker="o", markersize=4)
    ax.axvline(best_t, color="#eb6834", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ax.set_title(col, loc="left", fontsize=11, color="#0b0b0b")
    ax.set_xlabel("diffusion time t", color="#52514e")
fig.tight_layout()
fig.savefig(f"{HERE}/tune_val.png", dpi=160)
