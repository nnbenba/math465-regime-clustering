"""Cross-asset tables and figures from results/<ticker>/ (run after run_all.py)."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
from assets import ASSETS

os.makedirs("figures/assets", exist_ok=True)
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
REGIME = ["#bcd7ec", "#f6cf8f", "#e07b6a"]          # calm / normal / turbulent, as in 3a_prakash_oos figures
REGIME2 = ["#bcd7ec", "#e07b6a"]

done = []
for cfg in ASSETS:
    d = f"results/{cfg['ticker'].replace('^', '').replace('=', '_')}"
    if os.path.exists(f"{d}/oos_test.csv"):
        done.append((cfg, d))


def tag(cfg):
    return cfg["ticker"].replace("^", "")


# ------------------------------------------------------------------ full-sample summary (Section 4 of the writeup)
FS_METHODS = {"Diffusion map t=100": "Ours t=100", "Diffusion map t=10": "Ours t=10", "Prakash et al. (k=3)": "Prakash k=3",
              "k-means vol only": "k-means vol", "k-means vol+skew+kurt": "k-means v+s+k"}
rows = []
for cfg, d in done:
    fs = pd.read_csv(f"{d}/full_sample.csv", index_col=0)
    info = json.load(open(f"{d}/info.json"))
    eg = [i for i in fs.index if "eigengap" in i][0]
    for m, short in {**FS_METHODS, eg: f"Prakash eigengap (k={fs.loc[eg, 'k']})"}.items():
        r = fs.loc[m]
        row = {"asset": cfg["name"], "group": cfg["group"], "method": short, "k": r["k"],
               "switches": r["switches"], "silhouette": r["silhouette (W1 returns + vol)"],
               "eta2 log|r|": r["eta2 log|daily return|"], "stability ARI": r["ARI vs rerun without first year"],
               "daily vol per regime": r["daily vol per regime"]}
        for c in fs.columns:
            if c.endswith("share in top regime"):
                row["top-regime share: " + c.split(":")[0]] = r[c]
        rows.append(row)
full = pd.DataFrame(rows)
full.to_csv("results/summary_full_sample.csv", index=False)

# Wide view of the headline numbers
wide = full.pivot_table(index=["group", "asset"], columns="method",
                        values=["switches", "silhouette", "eta2 log|r|"], sort=False)
wide.to_csv("results/summary_full_sample_wide.csv")

# ------------------------------------------------------------------ out-of-sample summary (tune_t.py + 3a)
rows = []
for cfg, d in done:
    oos = pd.read_csv(f"{d}/oos_test.csv", index_col=0)
    info = json.load(open(f"{d}/info.json"))
    for m, r in oos.iterrows():
        short = (m.replace("Diffusion map", "Ours").replace(" (validation-selected)", " (validated)")
                 .replace(" (original configuration)", "").replace("Prakash et al. OOS", "Prakash"))
        flag = [c for c in oos.columns if c.endswith("first day in top regime")]
        rows.append({"asset": cfg["name"], "group": cfg["group"], "method": short, "k": r["k"],
                     "silhouette": r["silhouette (W1 space)"], "fwd-vol eta2": r["forward 20-day vol eta2"],
                     "switches": r["switches"], "first turbulent day (COVID)": r[flag[0]] if flag else "",
                     "test period": info["split"]["test"], "validated t": info["validation-selected t"]})
oos_all = pd.DataFrame(rows)
oos_all.to_csv("results/summary_oos.csv", index=False)


# ------------------------------------------------------------------ table images (same style as 3a)
def table_png(path, title, headers, cells, widths, bold=(), note=None, n_text=1):
    ROW_H, HEAD_H, PAD, FS = 0.4, 0.55, 0.2, 11.5
    W = sum(widths) + 2 * PAD; top = 0.75
    H = top + HEAD_H + ROW_H * sum(c is not None for c in cells) + (0.55 if note else 0.25)
    fig = plt.figure(figsize=(W, H), facecolor="white"); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.text(PAD, 0.38, title, fontsize=15, fontweight="bold", va="center")
    xs = np.r_[PAD, PAD + np.cumsum(widths)]
    put = lambda j, y, s, **kw: ax.text(xs[j] if j < n_text else xs[j + 1] - 0.05, y, s,
                                        ha="left" if j < n_text else "right", va="center", **kw)
    y = top; ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
    for j, h in enumerate(headers):
        put(j, y + HEAD_H / 2, h, fontsize=FS - 1.5, color="#444444")
    y += HEAD_H; ax.plot([PAD, W - PAD], [y, y], color="black", lw=0.6)
    for i, row in enumerate(cells):
        if row is None:            # group separator
            ax.plot([PAD, W - PAD], [y, y], color="#cccccc", lw=0.5); continue
        for j, c in enumerate(row):
            put(j, y + ROW_H / 2, c, fontsize=FS, fontweight="bold" if (i, j) in bold else "normal")
        y += ROW_H
    ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
    if note:
        ax.text(PAD, y + 0.3, note, fontsize=9, color="#555555", va="center")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=250, facecolor="white")
    plt.close(fig)


def fmt(x, p=2):
    return "–" if pd.isna(x) else f"{x:.{p}f}"


# Table 1: full-sample headline per asset: ours t=100 vs Prakash k=3 vs k-means moments
cells, bold = [], set()
heads = ["Asset", "Sil. ours", "Sil. Prakash", "Sil. k-m v+s+k", "η² ours", "η² Prakash",
         "Switches ours", "Switches Prakash", "Switches k-m v+s+k", "Stability ours", "Stability Prakash"]
for cfg, d in done:
    f = full[full.asset == cfg["name"]].set_index("method")
    o, p, v = f.loc["Ours t=100"], f.loc["Prakash k=3"], f.loc["k-means v+s+k"]
    i = len(cells)
    cells.append([cfg["name"], fmt(o.silhouette), fmt(p.silhouette), fmt(v.silhouette),
                  fmt(o["eta2 log|r|"]), fmt(p["eta2 log|r|"]), str(o.switches), str(p.switches), str(v.switches),
                  fmt(o["stability ARI"]), fmt(p["stability ARI"])])
    for js in [(1, 2, 3), (4, 5), (9, 10)]:
        vals = [float(cells[-1][j]) if cells[-1][j] != "–" else -9 for j in js]
        bold.add((i, js[int(np.argmax(vals))]))
    sw = [int(cells[-1][j]) for j in (6, 7, 8)]
    bold.add((i, (6, 7, 8)[int(np.argmin(sw))]))
table_png("figures/1_full_sample_quality", "Full sample: cluster quality, persistence and stability (k = 3)", heads, cells,
          [3.3, 0.95, 1.15, 1.3, 0.95, 1.1, 1.25, 1.45, 1.6, 1.3, 1.45], bold,
          note="Silhouette in W1 window space; η² of log|daily return|; stability = ARI with the same method refitted without the first year. "
               "Bold = best of the three.")

# Table 2: crisis capture, ours t=100, share of each event's days in the turbulent regime
cells = []
for cfg, d in done:
    f = full[full.asset == cfg["name"]].set_index("method")
    cols = [c for c in f.columns if c.startswith("top-regime share") and not pd.isna(f.loc["Ours t=100", c])]
    for c in cols:
        ev = c.split(": ", 1)[1]
        cells.append([cfg["name"] if c == cols[0] else "", ev] +
                     [f"{f.loc[m, c]:.0%}" for m in ["Ours t=100", "Prakash k=3", "k-means vol", "k-means v+s+k"]])
    cells.append(None)
table_png("figures/2_crisis_capture", "Full sample: share of each stress episode labelled turbulent",
          ["Asset", "Episode", "Ours t=100", "Prakash k=3", "k-means vol", "k-means v+s+k"], cells[:-1],
          [3.3, 2.6, 1.3, 1.4, 1.4, 1.6], n_text=2)

# Table 3: out-of-sample test
cells, bold = [], set()
for cfg, d in done:
    o = oos_all[oos_all.asset == cfg["name"]].set_index("method")
    k3 = o[o.k == 3]
    first = True
    for m, r in o.iterrows():
        i = len(cells)
        cells.append([cfg["name"] if first else "", m, str(r.k), fmt(r.silhouette, 3), fmt(r["fwd-vol eta2"], 3),
                      str(r.switches), r["first turbulent day (COVID)"] if isinstance(r["first turbulent day (COVID)"], str) else ""])
        first = False
        if r.k == 3:
            if r.silhouette == k3.silhouette.max(): bold.add((i, 3))
            if r["fwd-vol eta2"] == k3["fwd-vol eta2"].max(): bold.add((i, 4))
    cells.append(None)
table_png("figures/3_oos_test", "Out of sample: fit on data up to the validation end, scored once on the test period",
          ["Asset", "Method", "k", "Silhouette", "Fwd-vol η²", "Switches", "COVID flagged"], cells[:-1],
          [3.3, 3.2, 0.5, 1.2, 1.3, 1.1, 1.6], bold,
          note="Test period 2018–2020 (Bitcoin: 2023–2024). Bold = best among k = 3 methods for that asset.", n_text=2)

# Table 4: wins count, OOS, ours (t=100) vs each baseline
wins = []
for metric, better in [("silhouette", max), ("fwd-vol eta2", max), ("switches", min)]:
    for base in ["Prakash (fixed k)", "k-means, volatility", "k-means, vol + skew + kurtosis"]:
        n = w = 0
        for cfg, d in done:
            o = oos_all[oos_all.asset == cfg["name"]].set_index("method")
            ours = [m for m in o.index if m.startswith("Ours, t = 100")][0]
            if base not in o.index or cfg["ticker"] == "^GSPC" or o.loc[base, "k"] != 3 or pd.isna(o.loc[ours, metric]):
                continue
            n += 1
            a, b = o.loc[ours, metric], o.loc[base, metric]
            w += (a > b) if better is max else (a < b)
        wins.append({"metric": metric, "baseline": base, "ours better (new assets)": f"{w}/{n}"})
pd.DataFrame(wins).to_csv("results/summary_oos_wins.csv", index=False)


# ------------------------------------------------------------------ figures
def shade(ax, s, close, colors):
    edges = np.r_[0, np.flatnonzero(np.diff(s.to_numpy())) + 1, len(s)]
    dts = list(s.index) + [s.index[-1] + pd.Timedelta(days=1)]
    for a, b in zip(edges[:-1], edges[1:]):
        ax.axvspan(dts[a], dts[b], color=colors[int(s.iloc[a]) - 1], lw=0)
    ax.plot(close.index, close, color="#1a1a1a", lw=0.8)
    ax.set_xlim(close.index[0], close.index[-1])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


legend = [Patch(color=c, label=l) for c, l in zip(REGIME, ["Calm", "Normal", "Turbulent"])]

# Figure A: every asset, full sample, ours t=100 (the paper's Figure 1 at t = 100)
n = len(done)
fig, axes = plt.subplots(n, 1, figsize=(12, 1.55 * n + 0.9), facecolor="white")
for ax, (cfg, d) in zip(np.atleast_1d(axes), done):
    lab = pd.read_csv(f"{d}/full_sample_labels.csv", index_col=0, parse_dates=True)["Diffusion map t=100"]
    close = pd.read_csv(f"{d}/close.csv", index_col=0, parse_dates=True).iloc[:, 0].loc[lab.index[0]:]
    shade(ax, lab, close, REGIME)
    ax.set_yscale("log"); ax.set_yticks([]); ax.minorticks_off()
    ax.set_title(cfg["name"], loc="left", fontsize=10.5, fontweight="bold", pad=3)
    ax.xaxis.set_major_locator(mdates.YearLocator(2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.suptitle("Diffusion-map regimes (t = 100, full sample), price on a log scale", x=0.02, ha="left", fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0.025, 1, 0.985), h_pad=0.6)
for ext in ("png", "pdf"):
    fig.savefig(f"figures/4_full_sample_regimes_all_assets.{ext}", dpi=200, facecolor="white")
plt.close(fig)

# Figure B: per asset, full sample, t = 1 / 10 / 100 (the paper's Figure 1) and per asset OOS test-period figure
for cfg, d in done:
    labs = pd.read_csv(f"{d}/full_sample_labels.csv", index_col=0, parse_dates=True)
    close = pd.read_csv(f"{d}/close.csv", index_col=0, parse_dates=True).iloc[:, 0]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, facecolor="white")
    for ax, t in zip(axes, [1, 10, 100]):
        s = labs[f"Diffusion map t={t}"]
        shade(ax, s, close.loc[s.index[0]:], REGIME)
        ax.set_title(f"t = {t}", loc="left", fontsize=11, fontweight="bold")
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2)); axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"{cfg['name']}: diffusion-map clusters of the 60-day window ending each day", x=0.02, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.035, 1, 0.98))
    fig.savefig(f"figures/assets/{tag(cfg)}_diffusion_t1_t10_t100.png", dpi=170)
    plt.close(fig)

    tl = pd.read_csv(f"{d}/oos_test_labels.csv", index_col=0, parse_dates=True)
    oos = pd.read_csv(f"{d}/oos_test.csv", index_col=0)
    c = close.loc[tl.index[0]:tl.index[-1]]
    fig, axes = plt.subplots(len(tl.columns), 1, figsize=(11, 1.7 * len(tl.columns) + 0.8), sharex=True, facecolor="white")
    for ax, m in zip(axes, tl.columns):
        k = int(oos.loc[m, "k"])
        shade(ax, tl[m], c, REGIME if k == 3 else REGIME2)
        ax.set_title(m + ("  (2 regimes: calm / turbulent)" if k == 2 else ""), loc="left", fontsize=10.5, fontweight="bold")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle(f"{cfg['name']}: held-out test period regimes", x=0.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    fig.savefig(f"figures/assets/{tag(cfg)}_oos_test_regimes.png", dpi=170)
    plt.close(fig)

# Figure C: OOS silhouette and eta2 by asset, ours t=100 vs baselines (dot plot)
methods = ["Ours, t = 100", "Prakash (fixed k)", "k-means, volatility", "k-means, vol + skew + kurtosis"]
colors = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
names = [cfg["name"] for cfg, _ in done]
fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * n + 1.6), sharey=True, facecolor="white")
for ax, metric, title in zip(axes, ["silhouette", "fwd-vol eta2"], ["Test silhouette (W1 space)", "Test forward 20-day vol η²"]):
    for j, (m, col) in enumerate(zip(methods, colors)):
        xs, ys = [], []
        for i, nm in enumerate(names):
            o = oos_all[oos_all.asset == nm].set_index("method")
            mm = [x for x in o.index if x.startswith(m)]
            if mm:
                xs.append(o.loc[mm[0], metric]); ys.append(i)
        ax.scatter(xs, np.array(ys) + (j - 1.5) * 0.12, s=36, color=col, edgecolor="white", lw=1.2, label=m, zorder=3)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=9.5); ax.invert_yaxis()
    ax.grid(axis="x", color="#e1e0d9"); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
fig.suptitle("Out-of-sample test by asset (k = 3 methods)", x=0.02, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
for ext in ("png", "pdf"):
    fig.savefig(f"figures/5_oos_by_asset.{ext}", dpi=200, facecolor="white")
plt.close(fig)
print("saved", len(done), "assets")
