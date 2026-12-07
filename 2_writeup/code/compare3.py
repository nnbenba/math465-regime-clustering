"""Prakash et al. (2021) change-point spectral clustering vs diffusion-map clustering vs k-means.

Runs the user's math465proj.py unchanged (download replaced by the saved CSV), then adds:
  * Prakash et al. Section 2 + Appendix A: online Mood-test CPM (ARL0 = 10,000, startup 30) on daily log
    returns, W1 between segment return distributions, self-tuning affinity with K = ceil(sqrt(m)),
    L_sym = I - D^-1/2 A D^-1/2, k by eigengap, k-means on rows of the k smallest eigenvectors.
  * k-means on standardized per-window (volatility, skew, excess kurtosis).
"""
import runpy, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import skew, kurtosis, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.preprocessing import StandardScaler
import yfinance as yf

HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"
sys.path.insert(0, HERE)
from mood import mood_max

# ---------------------------------------------------------------- user's pipeline
_df = pd.read_csv("/Users/nesimbenba/sp500_daily_2007_2020.csv", index_col="date", parse_dates=True)
_df.columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
yf.download = lambda *a, **k: _df
plt.show = lambda *a, **k: None
g = runpy.run_path("/Users/nesimbenba/math465proj.py")
close, windows, window_returns = g["close"], g["windows"], g["window_returns"]
style_axis = g["style_axis"]

# ---------------------------------------------------------------- Prakash et al.
thr = np.load(f"{HERE}/thresholds.npy")


def h(t):
    # Thresholds simulated on a grid of lengths; interpolate, and hold the last value beyond the grid
    return np.interp(t, thr[:, 0], thr[:, 1])


def cpm_mood(x, startup=30):
    """Ross (2015) CPM with the Mood statistic: feed one point at a time, restart at each change point."""
    cps, s, N = [], 0, startup
    while N <= len(x):
        M, m = mood_max(x[s:N])
        if M > h(N - s):
            s = s + int(m)          # first segment is x[old s : s]
            cps.append(s)
            N = s + startup
        else:
            N += 1
    return cps


def prakash(returns, k=None):
    x = returns.to_numpy()
    cps = cpm_mood(x)
    bounds = [0, *cps, len(x)]
    segs = [x[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    m = len(segs)
    D = np.array([[wasserstein_distance(a, b) for b in segs] for a in segs])
    K = int(np.ceil(np.sqrt(m)))
    sigma = np.sort(D, axis=1)[:, K]                      # position 0 is the segment itself
    A = np.exp(-D**2 / np.outer(sigma, sigma))
    deg = A.sum(1)
    L_sym = np.eye(m) - A / np.sqrt(np.outer(deg, deg))
    lam, U = np.linalg.eigh(L_sym)                         # ascending
    gaps = np.diff(lam)                                    # gaps[i] = lambda_{i+2} - lambda_{i+1} (1-indexed)
    k_e = int(np.argmax(gaps[: m - 1]) + 1)                # k smallest eigenvalues sit below the largest gap
    k_use = k or k_e
    seg_lab = KMeans(k_use, n_init=20, random_state=0).fit_predict(U[:, :k_use])
    day_lab = np.repeat(seg_lab, [len(s) for s in segs])
    return dict(cps=[returns.index[c] for c in cps], lens=[len(s) for s in segs], lam=lam, k_e=k_e,
                k=k_use, seg_labels=seg_lab, labels=pd.Series(day_lab, index=returns.index))


def order_by_vol(labels, daily):
    rank = daily.groupby(labels).std().sort_values().index
    return labels.map({o: n for n, o in enumerate(rank, 1)})


returns = np.log(close).diff().dropna()

# Validation against the paper's table (S&P 500, 2008-2020: 19 segments, 5 clusters, sizes 3,8,4,3,1)
val = prakash(returns.loc["2008":"2020"])
print("\n===== PRAKASH VALIDATION, 2008-2020 =====")
print("segments:", len(val["lens"]), "| eigengap k:", val["k_e"],
      "| cluster sizes (segments):", np.bincount(val["seg_labels"]).tolist())
print("smallest eigenvalues of L_sym:", val["lam"][:8].round(3))

full = prakash(returns)
full3 = prakash(returns, k=3)
print("\n===== PRAKASH, 2007-2020 =====")
print("segments:", len(full["lens"]), "| min/median/max length:", min(full["lens"]), int(np.median(full["lens"])), max(full["lens"]))
print("change points:", [d.strftime("%Y-%m-%d") for d in full["cps"]])
print("eigengap k:", full["k_e"], "| smallest eigenvalues of L_sym:", full["lam"][:8].round(3))

# ---------------------------------------------------------------- k-means baseline on moments
r = window_returns
feat = pd.DataFrame({"vol": r.std(1, ddof=1), "skew": skew(r, axis=1), "kurt": kurtosis(r, axis=1)}, index=windows.index)
vsk = pd.Series(KMeans(3, n_init=20, random_state=0).fit_predict(StandardScaler().fit_transform(feat)), index=windows.index)

# ---------------------------------------------------------------- side by side, on common days
days = windows.index                                        # window-end days; every method has a label here
daily = returns.loc[days]
methods = {
    f"Prakash spectral (eigengap k={full['k_e']})": full["labels"],
    "Prakash spectral (k=3)": full3["labels"],
    "Diffusion map t=10": g["cluster_labels"][10],
    "Diffusion map t=100": g["cluster_labels"][100],
    "k-means vol+skew+kurt": vsk,
    "k-means vol only": g["baseline_labels"],
}
methods = {n: order_by_vol(l.loc[days], daily) for n, l in methods.items()}

crises = {"GFC": ("2008-09-15", "2009-03-31"), "Aug 2011": ("2011-08-01", "2011-10-31"), "COVID": ("2020-03-01", "2020-04-30")}
rows = []
for n, l in methods.items():
    top = l.max()
    rows.append({
        "method": n, "k": int(top),
        "days per cluster (low->high vol)": "/".join(str(c) for c in l.value_counts().sort_index()),
        "daily vol per cluster": "/".join(f"{v:.2%}" for v in daily.groupby(l).std().sort_index()),
        "switches": int((l != l.shift()).sum() - 1),
        **{f"{c} in top": f"{(l.loc[a:b] == top).mean():.0%}" for c, (a, b) in crises.items()},
        **{f"{c} in top 2": f"{(l.loc[a:b] >= top - 1).mean():.0%}" for c, (a, b) in crises.items()},
    })
table = pd.DataFrame(rows).set_index("method")
print("\n===== SIDE BY SIDE (labels on the same 3,466 trading days) =====")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(table.to_string())
names = list(methods)
print("\nPairwise ARI")
print(pd.DataFrame([[ari(methods[a], methods[b]) for b in names] for a in names], index=names, columns=names).round(3).to_string())

# Lag: first day after Lehman (2008-09-15) and after 2020-02-20 that each method puts in its top cluster
print("\nFirst day labelled top cluster after the crisis start")
for n, l in methods.items():
    print(f"  {n:40s}", *(l.loc[s:][l.loc[s:] == l.max()].index[0].strftime("%Y-%m-%d") for s in ["2008-09-15", "2020-02-20"]))

table.to_csv(f"{HERE}/side_by_side.csv")

# ---------------------------------------------------------------- figure
COLORS = ["#2a78d6", "#1baf7a", "#d6a52a", "#eb6834", "#c2304a", "#8a5cd1"]
show = [names[0], names[1], "Diffusion map t=100", "k-means vol+skew+kurt"]
fig, axes = plt.subplots(len(show), 1, figsize=(11, 14), facecolor="#fcfcfb", sharex=True)
for ax, n in zip(axes, show):
    style_axis(ax)
    l = methods[n]
    k = int(l.max())
    palette = COLORS[:k] if k > 3 else ["#2a78d6", "#eb6834", "#c2304a"]
    ax.plot(close.index, close, color="#c3c2b7", linewidth=0.8, zorder=1)
    for c in range(1, k + 1):
        d = l.index[l == c]
        ax.scatter(d, close.loc[d], s=5, color=palette[c - 1], linewidths=0, zorder=2,
                   label=f"Regime {c}: {len(d):,} days, daily vol {daily.loc[d].std():.2%}")
    if n.startswith("Prakash"):
        src = full if "eigengap" in n else full3
        for cp in src["cps"]:
            ax.axvline(cp, color="#898781", linewidth=0.5, linestyle=":", zorder=0)
    ax.set_title(n, loc="left", fontsize=13, color="#0b0b0b", pad=8)
    ax.set_ylabel("Close", color="#52514e")
    ax.set_ylim(0, close.max() * 1.1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelbottom=True)
    ax.margins(x=0.01)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor="#52514e", markerscale=3)
fig.suptitle("S&P 500 regimes, 2007–2020: Prakash et al. spectral clustering vs diffusion map vs k-means",
             x=0.07, ha="left", fontsize=13, color="#0b0b0b")
fig.tight_layout(h_pad=2)
fig.savefig(f"{HERE}/side_by_side.png", dpi=170)
print("\nsaved", f"{HERE}/side_by_side.png")
