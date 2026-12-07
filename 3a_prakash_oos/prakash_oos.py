"""Out-of-sample S&P 500 comparison with the published Prakash et al. (2021) Section 4 classifier.

Prakash et al., Section 4: fit the Mood-test CPM and spectral clustering on a historical window (the prior
4 years); then, on each new day, take the empirical distribution of the last n daily returns (n in 20-30)
and give it the regime of the nearest historical segment ("minimal distance ... to the set of segment
distributions"). We use W1 for that distance, as in their Section 2.2.

Everything here is causal: change points and clusters are fitted only on data up to the end of the training
period, a day's label uses returns up to and including that day, and no test observation is used to fit or
tune anything. Baseline hyperparameters (n, lookback) are chosen on the same two walk-forward validation
folds as the diffusion map, before the test set is scored.

Reuses tune_t_base.py (a copy of the project's tune_t.py) for the splits, the diffusion-map and k-means
test labels and the metric functions, and lib/prakash_lib.py (the project's CPM + spectral clustering).
"""
import os, sys, runpy, tempfile, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from scipy.stats import wasserstein_distance

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, f"{HERE}/lib")
import prakash_lib as pl

# ------------------------------------------------------------------ project pipeline (unchanged logic)
_cwd = os.getcwd()
os.chdir(tempfile.mkdtemp())            # math465proj.py saves its own figures to the cwd; keep them out of here
g = runpy.run_path(f"{HERE}/tune_t_base.py")
os.chdir(_cwd)
G = g["silhouette_on"].__globals__       # the namespace the metric functions read (med_r, med_v)
days, returns, tr, va, te = g["days"], g["returns"], g["tr"], g["va"], g["te"]
FOLDS, VAL_END, best_t = g["FOLDS"], g["VAL_END"], g["best_t"]
silhouette_on, fwd_eta2, cross_w1, S_R, S_V = g["silhouette_on"], g["fwd_eta2"], g["cross_w1"], g["S_R"], g["S_V"]

N_GRID = list(range(20, 31))             # published range: "4 to 6 trading weeks"
LOOKBACKS = {"4y (published)": 4, "all training history": None}
K_OPTIONS = {"k=3": 3, "eigengap k": None}


# ------------------------------------------------------------------ Prakash et al., out of sample
def fit_history(train_end, lookback_years, k):
    """CPM + spectral clustering on returns in the lookback window ending at train_end (training data only)."""
    end = pd.Timestamp(train_end)
    start = returns.index[0] if lookback_years is None else end - pd.DateOffset(years=lookback_years)
    ret = returns.loc[start:end]
    fit = pl.prakash(ret, k=k)
    x = ret.to_numpy()
    b = [0, *[ret.index.get_loc(c) for c in fit["cps"]], len(x)]
    segs = [x[a:z] for a, z in zip(b[:-1], b[1:])]
    # Regimes ranked 1..k by pooled daily volatility of their training segments (same convention as the others)
    pooled = pd.Series({c: np.concatenate([s for s, l in zip(segs, fit["seg_labels"]) if l == c]).std()
                        for c in np.unique(fit["seg_labels"])}).sort_values()
    rank = {c: i for i, c in enumerate(pooled.index, 1)}
    return dict(segs=segs, seg_regime=np.array([rank[l] for l in fit["seg_labels"]]), k=len(rank),
                k_e=fit["k_e"], n_segs=len(segs), start=ret.index[0], end=ret.index[-1],
                cps=[c.strftime("%Y-%m-%d") for c in fit["cps"]])


def classify(model, idx, n):
    """Label day d with the regime of the training segment nearest (W1) to its last n returns (through d)."""
    pos = returns.index.get_indexer(days[idx])
    x = returns.to_numpy()
    out = np.empty(len(idx), int)
    for i, p in enumerate(pos):
        w = x[p - n + 1:p + 1]
        out[i] = model["seg_regime"][np.argmin([wasserstein_distance(w, s) for s in model["segs"]])]
    return out


def set_scale(idx):
    """Silhouette scale from the training windows of the current fit, exactly as tune_t.py does."""
    G["med_r"] = np.median(cross_w1(S_R[idx], S_R[idx]))
    G["med_v"] = np.median(cross_w1(S_V[idx], S_V[idx]))


# ------------------------------------------------------------------ validation (train/val only)
val_rows, fits_log = [], []
for f_tr_end, f_va_end in FOLDS:
    f_tr = np.flatnonzero(days <= f_tr_end)
    f_va = np.flatnonzero((days > f_tr_end) & (days <= f_va_end))
    set_scale(f_tr)
    for kname, k in K_OPTIONS.items():
        for lname, lb in LOOKBACKS.items():
            m = fit_history(f_tr_end, lb, k)
            fits_log.append({"fold": f"train to {f_tr_end}", "k option": kname, "lookback": lname,
                             "fit period": f"{m['start'].date()} to {m['end'].date()}", "segments": m["n_segs"],
                             "eigengap k": m["k_e"], "k used": m["k"]})
            for n in N_GRID:
                lab = classify(m, f_va, n)
                val_rows.append({"fold": f_tr_end, "k option": kname, "lookback": lname, "n": n,
                                 "val silhouette": silhouette_on(f_va, lab),
                                 "val fwd-vol eta2": fwd_eta2(f_va, lab, f_va_end),
                                 "val regimes used": len(np.unique(lab))})
val_all = pd.DataFrame(val_rows)
crit = ["val silhouette", "val fwd-vol eta2"]
val = val_all.groupby(["k option", "lookback", "n"])[crit].mean()
# A configuration that collapses to a single regime on any fold (silhouette undefined) is not eligible;
# otherwise the fold average would silently skip the failing fold.
val["eligible"] = val_all.groupby(["k option", "lookback", "n"])["val regimes used"].min() >= 2
chosen = {}
for kname in K_OPTIONS:
    v = val.loc[kname]
    v = v[v["eligible"]].copy()
    v["mean rank"] = v[crit].rank(ascending=False).mean(1)
    best = v.sort_values(["mean rank", "val silhouette"], ascending=[True, False]).index[0]
    chosen[kname] = {"lookback": best[0], "n": int(best[1])}
    val.loc[(kname,) + best, "chosen"] = True
print("\nfits per fold:\n", pd.DataFrame(fits_log).to_string(index=False))
with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
    print("\nvalidation grid (fold means):\n", val.to_string())
print("\nchosen on validation:", chosen)

# ------------------------------------------------------------------ test (fit on 2007-2017 only, scored once)
set_scale(np.r_[tr, va])
test_labels = {}
for name, lab in g["test_labels"].items():
    if name.startswith("Diffusion"):
        t = int(name.split("=")[1].split()[0])
        name = f"Diffusion map, t = {t}" + (" (validation-selected)" if t == best_t else " (original configuration)")
    else:
        name = {"k-means vol+skew+kurt": "k-means, vol + skew + kurtosis", "k-means vol only": "k-means, volatility"}[name]
    test_labels[name] = np.asarray(lab)
test_fits = {}
for kname, k in K_OPTIONS.items():
    c = chosen[kname]
    m = fit_history(VAL_END, LOOKBACKS[c["lookback"]], k)
    test_fits[kname] = {kk: m[kk] for kk in ("n_segs", "k_e", "k", "cps")} | {"fit period": f"{m['start'].date()} to {m['end'].date()}"} | c
    label = f"Prakash et al. OOS, {kname} (k = {m['k']}; n = {c['n']}, {c['lookback']})"
    test_labels[label] = classify(m, te, c["n"])

ORDER = [n for n in test_labels if n.startswith("Diffusion") and "validation" in n] + \
        [n for n in test_labels if n.startswith("Diffusion") and "original" in n] + \
        [n for n in test_labels if n.startswith("Prakash")] + ["k-means, volatility", "k-means, vol + skew + kurtosis"]
rows = []
for name in ORDER:
    lab = test_labels[name]
    s = pd.Series(lab, index=days[te])
    top = int(s.max()) if not name.startswith("Prakash") else max(v["k"] for kk, v in test_fits.items() if kk in name)
    after = s.loc["2020-02-20":]
    rows.append({"method": name,
                 "silhouette (W1 space)": silhouette_on(te, lab),
                 "forward 20-day vol eta2": fwd_eta2(te, lab, "2020-12-31"),
                 "COVID: first day in top regime": (after[after == top].index.min().strftime("%Y-%m-%d")
                                                    if (after == top).any() else "never"),
                 "regime switches": int((s != s.shift()).sum() - 1),
                 "regimes (k)": top,
                 "test days per regime (low to high vol)": "/".join(str((s == c).sum()) for c in range(1, top + 1))})
res = pd.DataFrame(rows).set_index("method")
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
    print("\n===== TEST, 2018-2020 =====\n", res.to_string())

os.makedirs(f"{HERE}/results", exist_ok=True)
res.to_csv(f"{HERE}/results/test_results.csv")
val.to_csv(f"{HERE}/results/prakash_validation_grid.csv")
pd.DataFrame(fits_log).to_csv(f"{HERE}/results/prakash_validation_fits.csv", index=False)
json.dump({"diffusion validation-selected t": best_t, "prakash chosen on validation": chosen,
           "prakash test fits": test_fits}, open(f"{HERE}/results/selection.json", "w"), indent=2, default=str)
pd.DataFrame({n: test_labels[n] for n in ORDER}, index=days[te]).to_csv(f"{HERE}/results/test_labels.csv")

# ------------------------------------------------------------------ results table image (same style as the slides)
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]


def table_png(path, title, headers, cells, widths, bold=()):
    ROW_H, HEAD_H, PAD, FS = 0.44, 0.5, 0.2, 13
    W = sum(widths) + 2 * PAD; top = 0.75
    H = top + HEAD_H + ROW_H * len(cells) + 0.25
    fig = plt.figure(figsize=(W, H), facecolor="white"); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.text(PAD, 0.38, title, fontsize=16, fontweight="bold", va="center")
    xs = np.r_[PAD, PAD + np.cumsum(widths)]
    put = lambda j, y, s, **kw: ax.text(xs[0] if j == 0 else xs[j + 1] - 0.05, y, s, ha="left" if j == 0 else "right", va="center", **kw)
    y = top; ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
    for j, h in enumerate(headers):
        put(j, y + HEAD_H / 2, h, fontsize=FS - 1, color="#444444")
    y += HEAD_H; ax.plot([PAD, W - PAD], [y, y], color="black", lw=0.6)
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            put(j, y + ROW_H / 2, c, fontsize=FS, fontweight="bold" if (i, j) in bold else "normal")
        y += ROW_H
    ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def short_name(n):
    if n.startswith("Diffusion"):
        return n.replace("Diffusion map", "Ours").replace(" (validation-selected)", " (validated)").replace(" (original configuration)", " (original)")
    if n.startswith("Prakash"):
        return "Prakash et al. (fixed k)" if ", k=3" in n else "Prakash et al. (eigengap k)"
    return n


short = {n: short_name(n) for n in ORDER}
cells, bold = [], set()
for i, n in enumerate(ORDER):
    r = res.loc[n]
    d = r["COVID: first day in top regime"]
    cells.append([short[n], str(r["regimes (k)"]), f"{r['silhouette (W1 space)']:.3f}", f"{r['forward 20-day vol eta2']:.3f}",
                  pd.Timestamp(d).strftime("%-d %b %Y") if d != "never" else "never", str(r["regime switches"])])
# Silhouette and eta2 depend on k, so the best value is marked among the k = 3 methods only
k3 = res[res["regimes (k)"] == 3]
for j, col in [(2, "silhouette (W1 space)"), (3, "forward 20-day vol eta2")]:
    bold.add((ORDER.index(k3[col].idxmax()), j))
cov = pd.to_datetime(res["COVID: first day in top regime"].replace("never", pd.NA))
for i, n in enumerate(ORDER):
    if cov[n] == cov.min():
        bold.add((i, 4))
table_png(f"{HERE}/figures/test_results_table", "S&P 500 out-of-sample test, 2018–2020",
          ["Method", "k", "Silhouette", "Forward-vol η²", "COVID flagged", "Switches"], cells,
          [3.9, 0.6, 1.5, 1.9, 1.9, 1.3], bold)

# ------------------------------------------------------------------ test-period figure
close = g["close"].loc[days[te][0]:days[te][-1]]
fig, axes = plt.subplots(len(ORDER), 1, figsize=(13, 2.05 * len(ORDER) + 0.8), sharex=True, facecolor="white")
for ax, n in zip(axes, ORDER):
    s = pd.Series(test_labels[n], index=days[te])
    k = int(res.loc[n, "regimes (k)"])
    # Same colours for every method: lowest-vol regime calm, highest-vol regime turbulent
    cols = {2: ["#bcd7ec", "#e07b6a"], 3: ["#bcd7ec", "#f6cf8f", "#e07b6a"]}.get(k) or \
        plt.get_cmap("RdYlBu_r")(np.linspace(0.25, 0.85, k))
    edges = np.r_[0, np.flatnonzero(np.diff(s.to_numpy())) + 1, len(s)]
    dts = list(s.index) + [s.index[-1] + pd.Timedelta(days=1)]
    for a, b in zip(edges[:-1], edges[1:]):
        ax.axvspan(dts[a], dts[b], color=cols[s.iloc[a] - 1], lw=0)
    ax.plot(close.index, close, color="#1a1a1a", lw=0.9)
    extra = "  (2 regimes: calm / turbulent)" if k == 2 else ""
    ax.set_title(short[n] + extra, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlim(close.index[0], close.index[-1])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.set_ylabel("S&P 500", fontsize=9)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(["#bcd7ec", "#f6cf8f", "#e07b6a"], ["Calm", "Normal", "Turbulent"])],
           loc="lower center", ncol=3, frameon=False, fontsize=10.5)
fig.suptitle("S&P 500 regimes on the held-out test period (fit on 2007–2017 only)", x=0.06, ha="left", fontsize=15, fontweight="bold")
fig.tight_layout(rect=(0, 0.03, 1, 0.98))
for ext in ("png", "pdf"):
    fig.savefig(f"{HERE}/figures/test_period_regimes.{ext}", dpi=250, facecolor="white")
print("saved")
