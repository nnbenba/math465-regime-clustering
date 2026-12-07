"""Run the paper's real-data experiments on one asset.

Mirrors, for any price series:
  * Section 4 of the writeup (full sample): 1_original/math465proj.py run unchanged (diffusion map t = 1, 10, 100
    and volatility k-means), plus Prakash et al. spectral clustering (k = 3 and eigengap k) and k-means on
    volatility, skewness and kurtosis, as in 2_writeup/code/compare.py, compare3.py and quality.py:
    cluster sizes and volatilities, regime switches, crisis capture, pairwise ARI, silhouette in W1 space,
    eta^2 of log|r|, and stability when the first year is dropped.
  * "Choosing t out of sample" (2_writeup/code/tune_t.py) and the Prakash et al. Section 4 out-of-sample baseline
    (3a_prakash_oos/prakash_oos.py): walk-forward validation of t, test-period silhouette, forward-volatility eta^2,
    first day flagged turbulent in an event, and switches.

The functions below are copies of the project's code with the S&P-specific dates and paths turned into arguments.
No project file is modified; math465proj.py is executed as is with yfinance.download replaced by the asset's prices.
"""
import os, sys, json, runpy, tempfile
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
from sklearn.preprocessing import StandardScaler
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, f"{HERE}/lib")
import prakash_lib as pl

N_COMP, N_CLUST, H = 3, 3, 20
T_GRID = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
N_GRID = list(range(20, 31))
LOOKBACKS = {"4y (published)": 4, "all training history": None}
K_OPTIONS = {"k=3": 3, "eigengap k": None}


def load_prices(path):
    """Read a CSV in the project's layout. Close is replaced by the adjusted close so that ETF splits and
    distributions do not create artificial returns (for ^GSPC the two are identical)."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    out = pd.DataFrame({"Open": df["open"], "High": df["high"], "Low": df["low"], "Close": df["adj_close"],
                        "Adj Close": df["adj_close"], "Volume": df["volume"]}).dropna(subset=["Close"])
    out = out[out["Close"] > 0]
    out.index.name = "date"
    return out


def run_original(prices):
    """Execute 1_original/math465proj.py unchanged on these prices (figures go to a temporary folder)."""
    real_download, real_show = yf.download, plt.show
    yf.download = lambda *a, **k: prices
    plt.show = lambda *a, **k: None
    cwd = os.getcwd()
    os.chdir(tempfile.mkdtemp())
    try:
        g = runpy.run_path(f"{REPO}/1_original/math465proj.py", run_name="original")
    finally:
        os.chdir(cwd)
        yf.download, plt.show = real_download, real_show
        plt.close("all")
    return g


def order_by_vol(labels, daily):
    # compare3.py: regimes ranked 1..k by the daily volatility of their days
    rank = daily.groupby(labels).std().sort_values().index
    return labels.map({o: n for n, o in enumerate(rank, 1)})


def eta2(y, labels):
    return 1 - y.groupby(labels).transform(lambda s: s - s.mean()).pow(2).sum() / (y - y.mean()).pow(2).sum()


def vsk_labels(win):
    r = np.diff(np.log(win.to_numpy()), axis=1)
    f = np.c_[r.std(1, ddof=1), skew(r, axis=1), kurtosis(r, axis=1)]
    return pd.Series(KMeans(3, n_init=20, random_state=0).fit_predict(StandardScaler().fit_transform(f)), index=win.index)


# ====================================================================== full sample (Section 4 of the writeup)
def full_sample(g, events):
    close, windows = g["close"], g["windows"]
    days = windows.index
    returns = np.log(close).diff().dropna()
    daily = returns.loc[days]

    full = pl.prakash(returns)
    full3 = pl.prakash(returns, k=3)
    methods = {
        "Diffusion map t=1": g["cluster_labels"][1],
        "Diffusion map t=10": g["cluster_labels"][10],
        "Diffusion map t=100": g["cluster_labels"][100],
        "Prakash et al. (k=3)": full3["labels"],
        f"Prakash et al. (eigengap k={full['k_e']})": full["labels"],
        "k-means vol only": g["baseline_labels"],
        "k-means vol+skew+kurt": vsk_labels(windows),
    }
    methods = {n: order_by_vol(l.loc[days], daily) for n, l in methods.items()}

    # quality.py: silhouette in W1 window space (returns and vol, each scaled by its median) and eta^2 of log|r|
    w1_ret, w1_vol = g["w1_returns"].to_numpy(), g["w1_vol"].to_numpy()
    w1_both = w1_ret / np.median(w1_ret) + w1_vol / np.median(w1_vol)
    log_abs = np.log(np.abs(daily) + 1e-6)

    rows = []
    for n, l in methods.items():
        top = int(l.max())
        ev = {}
        for e, (a, b) in events.items():
            seg = l.loc[a:b]
            ev[f"{e}: share in top regime"] = (seg == top).mean() if len(seg) else np.nan
        rows.append({
            "method": n, "k": top,
            "days per regime (low to high vol)": "/".join(str(c) for c in l.value_counts().sort_index()),
            "daily vol per regime": "/".join(f"{v:.2%}" for v in daily.groupby(l).std().sort_index()),
            "switches": int((l != l.shift()).sum() - 1),
            "silhouette (W1 returns + vol)": silhouette_score(w1_both, l, metric="precomputed") if l.nunique() > 1 else np.nan,
            "eta2 log|daily return|": eta2(log_abs, l),
            **ev,
        })
    table = pd.DataFrame(rows).set_index("method")

    # quality.py stability (a): rerun each method without the first year and compare on the shared days
    late_start = days[0] + pd.DateOffset(years=1)
    late = days[days >= late_start]
    d_late = g["diffusion_clusters"](windows.loc[late_start:])["labels"]
    p3_late = pl.prakash(returns.loc[late_start:], k=3)["labels"]
    pe_late = pl.prakash(returns.loc[late_start:])["labels"]
    rerun = {
        "Diffusion map t=1": d_late[1], "Diffusion map t=10": d_late[10], "Diffusion map t=100": d_late[100],
        "Prakash et al. (k=3)": p3_late, f"Prakash et al. (eigengap k={full['k_e']})": pe_late,
        "k-means vol+skew+kurt": vsk_labels(windows.loc[late_start:]),
    }
    table["ARI vs rerun without first year"] = pd.Series({n: ari(methods[n].loc[late], l.loc[late]) for n, l in rerun.items()})

    names = list(methods)
    pair = pd.DataFrame([[ari(methods[a], methods[b]) for b in names] for a in names], index=names, columns=names)
    info = {"eigenvalues of P": [float(x) for x in g["lambdas"][:5]], "windows": int(len(days)),
            "first window": str(days[0].date()), "last window": str(days[-1].date()),
            "prakash segments": len(full["lens"]), "prakash eigengap k": int(full["k_e"]),
            "prakash change points": [c.strftime("%Y-%m-%d") for c in full["cps"]]}
    return table, pair, methods, info


# ====================================================================== out of sample (tune_t.py + prakash_oos.py)
def cross_w1(A, B):
    out = np.empty((len(A), len(B)))
    for i, a in enumerate(A):
        out[i] = np.abs(B - a).mean(1)
    return out


def out_of_sample(g, folds, val_end, test_end, flag_event):
    close, windows = g["close"], g["windows"]
    W_RET, W_VOL = g["window_returns"], g["window_vol"]
    S_R, S_V = np.sort(W_RET, 1), np.sort(W_VOL, 1)
    days = windows.index
    returns = np.log(close).diff().dropna()
    tr = np.flatnonzero(days <= folds[-1][0])
    va = np.flatnonzero((days > folds[-1][0]) & (days <= val_end))
    te = np.flatnonzero((days > val_end) & (days <= test_end))
    scale = {}

    def fit(idx):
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
        Dr, Dv = cross_w1(S_R[new], S_R[m["idx"]]), cross_w1(S_V[new], S_V[m["idx"]])
        nr, nv = np.sort(Dr, 1)[:, m["K"] - 1], np.sort(Dv, 1)[:, m["K"] - 1]
        A = np.exp(-Dr**2 / np.outer(nr, m["sr"])) * np.exp(-Dv**2 / np.outer(nv, m["sv"]))
        return (A / A.sum(1, keepdims=True)) @ m["phi"] / m["lam"]

    def labels_for(m, new_phi, t):
        emb_tr = m["lam"] ** t * m["phi"]
        km = KMeans(N_CLUST, n_init=20, random_state=0).fit(emb_tr)
        vol_tr = W_RET[m["idx"]].std(1)
        rank = pd.Series(vol_tr).groupby(km.labels_).mean().sort_values().index
        remap = {o: n for n, o in enumerate(rank, 1)}
        return np.vectorize(remap.get)(km.predict(m["lam"] ** t * new_phi))

    def set_scale(idx):
        scale["r"] = np.median(cross_w1(S_R[idx], S_R[idx]))
        scale["v"] = np.median(cross_w1(S_V[idx], S_V[idx]))

    def silhouette_on(idx, lab):
        if len(np.unique(lab)) < 2:
            return np.nan
        D = cross_w1(S_R[idx], S_R[idx]) / scale["r"] + cross_w1(S_V[idx], S_V[idx]) / scale["v"]
        return silhouette_score(D, lab, metric="precomputed")

    fwd_vol = np.log(returns[::-1].rolling(H).std()[::-1].shift(-1))

    def fwd_eta2(idx, lab, period_end):
        d = days[idx]
        keep = (d <= returns.loc[:period_end].index[-H - 1]) & fwd_vol.reindex(d).notna().to_numpy()
        y = fwd_vol.reindex(d[keep]).to_numpy()
        l = np.asarray(lab)[keep]
        resid = sum(((y[l == c] - y[l == c].mean()) ** 2).sum() for c in np.unique(l))
        return 1 - resid / ((y - y.mean()) ** 2).sum()

    # ---------------- diffusion map: choose t on walk-forward folds (tune_t.py)
    crit = ["val silhouette", "val fwd-vol eta2", "val stability (ARI)"]
    rng = np.random.default_rng(0)
    fold_tables = []
    for f_tr_end, f_va_end in folds:
        f_tr = np.flatnonzero(days <= f_tr_end)
        f_va = np.flatnonzero((days > f_tr_end) & (days <= f_va_end))
        m_f = fit(f_tr)
        set_scale(f_tr)
        phi_f = nystrom(m_f, f_va)
        subs = [np.sort(rng.choice(f_tr, int(0.8 * len(f_tr)), replace=False)) for _ in range(3)]
        sub_models = [fit(s) for s in subs]
        sub_phi = [nystrom(s, f_va) for s in sub_models]
        rows = []
        for t in T_GRID:
            lab = labels_for(m_f, phi_f, t)
            stab = np.mean([ari(lab, labels_for(sm, sp, t)) for sm, sp in zip(sub_models, sub_phi)])
            rows.append({"t": t, "val silhouette": silhouette_on(f_va, lab), "val fwd-vol eta2": fwd_eta2(f_va, lab, f_va_end),
                         "val stability (ARI)": stab})
        fold_tables.append(pd.DataFrame(rows).set_index("t"))
    val = sum(t[crit] for t in fold_tables) / len(fold_tables)
    val["mean rank"] = val[crit].rank(ascending=False).mean(1)
    best_t = int(val.sort_values(["mean rank", "val silhouette"], ascending=[True, False]).index[0])

    trva = np.r_[tr, va]
    m_tv = fit(trva)
    phi_te = nystrom(m_tv, te)
    test_labels = {}
    for t in sorted({best_t, 100}):
        name = f"Diffusion map, t = {t}" + (" (validation-selected)" if t == best_t else " (original configuration)")
        test_labels[name] = labels_for(m_tv, phi_te, t)

    def kmeans_feats(idx, kind):
        r = W_RET[idx]
        cols = [r.std(1, ddof=1)] + ([skew(r, axis=1), kurtosis(r, axis=1)] if kind == "vsk" else [])
        return np.c_[tuple(cols)]

    for kind, name in [("vol", "k-means, volatility"), ("vsk", "k-means, vol + skew + kurtosis")]:
        sc = StandardScaler().fit(kmeans_feats(trva, kind))
        km = KMeans(N_CLUST, n_init=20, random_state=0).fit(sc.transform(kmeans_feats(trva, kind)))
        rank = pd.Series(W_RET[trva].std(1)).groupby(km.labels_).mean().sort_values().index
        remap = {o: n for n, o in enumerate(rank, 1)}
        test_labels[name] = np.vectorize(remap.get)(km.predict(sc.transform(kmeans_feats(te, kind))))

    # ---------------- Prakash et al. Section 4 classifier (prakash_oos.py)
    def fit_history(train_end, lookback_years, k):
        end = pd.Timestamp(train_end)
        start = returns.index[0] if lookback_years is None else end - pd.DateOffset(years=lookback_years)
        ret = returns.loc[start:end]
        fitp = pl.prakash(ret, k=k)
        x = ret.to_numpy()
        b = [0, *[ret.index.get_loc(c) for c in fitp["cps"]], len(x)]
        segs = [x[a:z] for a, z in zip(b[:-1], b[1:])]
        pooled = pd.Series({c: np.concatenate([s for s, l in zip(segs, fitp["seg_labels"]) if l == c]).std()
                            for c in np.unique(fitp["seg_labels"])}).sort_values()
        rank = {c: i for i, c in enumerate(pooled.index, 1)}
        return dict(segs=segs, seg_regime=np.array([rank[l] for l in fitp["seg_labels"]]), k=len(rank),
                    k_e=fitp["k_e"], n_segs=len(segs), start=ret.index[0], end=ret.index[-1])

    def classify(model, idx, n):
        pos = returns.index.get_indexer(days[idx])
        x = returns.to_numpy()
        out = np.empty(len(idx), int)
        for i, p in enumerate(pos):
            w = x[p - n + 1:p + 1]
            out[i] = model["seg_regime"][np.argmin([wasserstein_distance(w, s) for s in model["segs"]])]
        return out

    val_rows = []
    for f_tr_end, f_va_end in folds:
        f_tr = np.flatnonzero(days <= f_tr_end)
        f_va = np.flatnonzero((days > f_tr_end) & (days <= f_va_end))
        set_scale(f_tr)
        for kname, k in K_OPTIONS.items():
            for lname, lb in LOOKBACKS.items():
                m = fit_history(f_tr_end, lb, k)
                for n in N_GRID:
                    lab = classify(m, f_va, n)
                    val_rows.append({"fold": f_tr_end, "k option": kname, "lookback": lname, "n": n,
                                     "val silhouette": silhouette_on(f_va, lab),
                                     "val fwd-vol eta2": fwd_eta2(f_va, lab, f_va_end),
                                     "val regimes used": len(np.unique(lab))})
    val_all = pd.DataFrame(val_rows)
    pcrit = ["val silhouette", "val fwd-vol eta2"]
    pval = val_all.groupby(["k option", "lookback", "n"])[pcrit].mean()
    pval["eligible"] = val_all.groupby(["k option", "lookback", "n"])["val regimes used"].min() >= 2
    chosen = {}
    for kname in K_OPTIONS:
        v = pval.loc[kname]
        v = v[v["eligible"]].copy()
        if v.empty:                       # every configuration collapses to one regime on some fold
            continue
        v["mean rank"] = v[pcrit].rank(ascending=False).mean(1)
        best = v.sort_values(["mean rank", "val silhouette"], ascending=[True, False]).index[0]
        chosen[kname] = {"lookback": best[0], "n": int(best[1])}

    set_scale(trva)
    prakash_k = {}
    for kname, k in K_OPTIONS.items():
        if kname not in chosen:
            continue
        c = chosen[kname]
        m = fit_history(val_end, LOOKBACKS[c["lookback"]], k)
        name = "Prakash et al. OOS (fixed k)" if k else "Prakash et al. OOS (eigengap k)"
        test_labels[name] = classify(m, te, c["n"])
        prakash_k[name] = m["k"]
        chosen[kname] |= {"segments": m["n_segs"], "k": m["k"], "fit period": f"{m['start'].date()} to {m['end'].date()}"}

    order = [n for n in test_labels if "validation" in n] + [n for n in test_labels if "original" in n] + \
            [n for n in test_labels if n.startswith("Prakash")] + ["k-means, volatility", "k-means, vol + skew + kurtosis"]
    rows = []
    for name in order:
        lab = test_labels[name]
        s = pd.Series(lab, index=days[te])
        top = prakash_k.get(name, N_CLUST)
        row = {"method": name, "k": top,
               "silhouette (W1 space)": silhouette_on(te, lab),
               "forward 20-day vol eta2": fwd_eta2(te, lab, test_end),
               "switches": int((s != s.shift()).sum() - 1),
               "test days per regime (low to high vol)": "/".join(str((s == c).sum()) for c in range(1, top + 1))}
        if flag_event:
            ev_name, ev_start = flag_event
            after = s.loc[ev_start:]
            row[f"{ev_name}: first day in top regime"] = after[after == top].index.min().strftime("%Y-%m-%d") if (after == top).any() else "never"
        rows.append(row)
    res = pd.DataFrame(rows).set_index("method")
    info = {"validation-selected t": best_t, "prakash chosen": chosen,
            "split": {"folds": folds, "test": f"{days[te][0].date()} to {days[te][-1].date()}",
                      "train+val windows": int(len(trva)), "test windows": int(len(te))}}
    return res, val, info, pd.DataFrame(test_labels, index=days[te])[order]


def run_asset(cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    prices = load_prices(cfg["csv"]).loc[cfg["start"]:cfg["end"]]
    g = run_original(prices)
    table, pair, methods, info = full_sample(g, cfg["events"])
    table.to_csv(f"{out_dir}/full_sample.csv")
    pair.to_csv(f"{out_dir}/pairwise_ari.csv")
    pd.DataFrame(methods).to_csv(f"{out_dir}/full_sample_labels.csv")
    oos, val, oinfo, test_labels = out_of_sample(g, cfg["folds"], cfg["val_end"], cfg["end"], cfg.get("flag_event"))
    oos.to_csv(f"{out_dir}/oos_test.csv")
    val.to_csv(f"{out_dir}/oos_t_validation.csv")
    test_labels.to_csv(f"{out_dir}/oos_test_labels.csv")
    g["close"].to_csv(f"{out_dir}/close.csv")
    json.dump({"asset": cfg["name"], "ticker": cfg["ticker"], **info, **oinfo}, open(f"{out_dir}/info.json", "w"), indent=2, default=str)
    return table, oos
