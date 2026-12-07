"""Tables and figures from the saved benchmark results (run run_benchmark.py first)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import oos_lib as L

R, F = f"{L.HERE}/results", f"{L.HERE}/figures"
df = pd.read_csv(f"{R}/oos_per_series.csv")
full = pd.read_csv(f"{R}/fullsample_per_series.csv")
tests = pd.read_csv(f"{R}/wilcoxon.csv")
cfg = json.load(open(f"{R}/prakash_tuning.json"))
cols = ["ARI all", "ARI clean", "delay (days)", "extra switches"]
EXP_SHORT = {e: s for e, s in zip(L.EXPS, ["Vol only", "Vol (GARCH)", "Shape only", "Vol + shape"])}
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]


def table_png(path, title, headers, cells, widths, bold=(), note=None):
    ROW_H, HEAD_H, PAD, FS = 0.44, 0.5, 0.2, 13
    W = sum(widths) + 2 * PAD; top = 0.75
    H = top + HEAD_H + ROW_H * len(cells) + (0.6 if note else 0.25)
    fig = plt.figure(figsize=(W, H), facecolor="white"); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.text(PAD, 0.38, title, fontsize=16, fontweight="bold", va="center")
    xs = np.r_[PAD, PAD + np.cumsum(widths)]
    put = lambda j, y, s, **kw: ax.text(xs[0] if j == 0 else xs[j + 1] - 0.05, y, s,
                                        ha="left" if j == 0 else "right", va="center", **kw)
    y = top; ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
    for j, h in enumerate(headers):
        put(j, y + HEAD_H / 2, h, fontsize=FS - 1, color="#444444")
    y += HEAD_H; ax.plot([PAD, W - PAD], [y, y], color="black", lw=0.6)
    for i, row in enumerate(cells):
        for j, c in enumerate(row):
            put(j, y + ROW_H / 2, c, fontsize=FS, fontweight="bold" if (i, j) in bold else "normal")
        y += ROW_H
    ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
    if note:
        ax.text(PAD, y + 0.33, note, fontsize=10.5, color="#444444", va="center")
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def pfmt(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def best(series, lower=False):
    return series.idxmin() if lower else series.idxmax()


# ------------------------------------------------------------------ 1. aggregate table
agg = df.groupby("method")[cols].mean().reindex(L.METHODS)
pv = tests[(tests.ours == L.METHODS[0]) & (tests.scope == "All 100") & (tests.metric == "ARI all")].set_index("vs")["p"]
names = {m: m for m in L.METHODS}
names["Prakash et al. (k = 3)"] = f"Prakash et al. (k = 3, n = {cfg['k=3']['n']})"
names["Prakash et al. (eigengap k)"] = f"Prakash et al. (eigengap k, n = {cfg['eigengap']['n']})"
names["Prakash et al. (k = 3, extended n)"] = f"Prakash et al. (k = 3, n = {cfg['k=3, extended n']['n']})†"
cells, bold = [], set()
for i, m in enumerate(L.METHODS):
    a = agg.loc[m]
    cells.append([names[m], f"{a['ARI all']:.3f}", f"{a['ARI clean']:.3f}", f"{a['delay (days)']:.1f}",
                  f"{a['extra switches']:+.1f}", "—" if m == L.METHODS[0] else pfmt(pv[m])])
bold |= {(L.METHODS.index(best(agg["ARI all"])), 1), (L.METHODS.index(best(agg["ARI clean"])), 2),
         (L.METHODS.index(best(agg["delay (days)"], True)), 3), (L.METHODS.index(best(agg["extra switches"].abs(), True)), 4)}
table_png(f"{F}/1_aggregate_table", "Fully out-of-sample synthetic benchmark (100 held-out series)",
          ["Method", "ARI, all days", "ARI, clean days", "Delay (days)", "Extra switches", "p vs ours (ARI)"],
          cells, [4.4, 1.6, 1.8, 1.6, 1.8, 1.9], bold,
          note="Fit on days 0–999, scored on days 1000–1999. p: paired Wilcoxon vs Ours, t = 100. "
               "† n tuned beyond the published 20–30 range (sensitivity).")

# ------------------------------------------------------------------ 2. ARI by experiment
by = df.pivot_table(index="method", columns="experiment", values="ARI all").reindex(L.METHODS)
by["All 100"] = agg["ARI all"]
cells, bold = [], set()
for i, m in enumerate(L.METHODS):
    cells.append([names[m]] + [f"{v:.2f}" for v in by.loc[m]])
for j, c in enumerate(by.columns, 1):
    bold.add((L.METHODS.index(by[c].idxmax()), j))
table_png(f"{F}/2_ari_by_experiment_table", "All-days ARI by regime type (out of sample)",
          ["Method"] + [EXP_SHORT.get(c, c) for c in by.columns], cells, [4.4, 1.4, 1.6, 1.6, 1.6, 1.4], bold)

# ------------------------------------------------------------------ 3. grouped bar chart
show = L.METHODS[:6]
colors = ["#1f4e79", "#5b9bd5", "#c55a11", "#f4b183", "#7f7f7f", "#bfbfbf"]
groups = L.EXPS + ["All 100"]
fig, ax = plt.subplots(figsize=(12, 5.2), facecolor="white")
wbar = 0.13
for j, m in enumerate(show):
    means, ses = [], []
    for g in groups:
        v = df[df.method == m]["ARI all"] if g == "All 100" else df[(df.method == m) & (df.experiment == g)]["ARI all"]
        means.append(v.mean()); ses.append(v.std(ddof=1) / np.sqrt(len(v)))
    x = np.arange(len(groups)) + (j - (len(show) - 1) / 2) * wbar
    ax.bar(x, means, wbar * 0.92, yerr=ses, color=colors[j], label=m, error_kw=dict(lw=0.8, capsize=2, ecolor="#333333"))
ax.set_xticks(np.arange(len(groups)))
ax.set_xticklabels([EXP_SHORT.get(g, g) for g in groups], fontsize=12)
ax.axvline(len(groups) - 1.5, color="#999999", lw=0.8, ls=":")
ax.set_ylabel("Mean ARI, all test days", fontsize=12)
ax.set_ylim(0, 0.7)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(ncol=3, frameon=False, fontsize=10.5, loc="upper left")
ax.set_title("Out-of-sample ARI by regime type (error bars: ±1 standard error, 25 series per type)",
             loc="left", fontsize=14, fontweight="bold")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{F}/3_ari_by_experiment_bars.{ext}", dpi=300, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ 4. representative series
o = df[df.method == L.METHODS[0]].set_index("seed")["ARI all"]
p = df[df.method == L.METHODS[2]].set_index("seed")["ARI all"]
gap = np.maximum((o - o.mean()).abs(), (p - p.mean()).abs())
seed = int(gap.idxmin())
exp = df[df.seed == seed]["experiment"].iloc[0]
rows, meta, det = L.run_series(exp, seed, cfg["k=3"]["n"], cfg["eigengap"]["n"], cfg["k=3, extended n"]["n"], keep=True)
print(f"representative: {exp} seed {seed}: ours {o[seed]:.3f} (mean {o.mean():.3f}), Prakash {p[seed]:.3f} (mean {p.mean():.3f})")
COL = {1: "#bcd7ec", 2: "#f6cf8f", 3: "#e07b6a", -1: "#dddddd"}
NAMES = {1: "Regime 1 (calm)", 2: "Regime 2", 3: "Regime 3 (most volatile)"}
r, truth = det["r"], det["truth"]
price = 100 * np.exp(np.cumsum(r))
panels = [("Ground truth", truth[L.TE_ENDS], None),
          ("Ours, t = 100 (frozen model + Nyström)", np.array([det["maps"][L.METHODS[0]].get(int(x), -1) for x in det["preds"][L.METHODS[0]]]), o[seed]),
          (f"Prakash et al., k = 3 (Section 4 classifier, n = {cfg['k=3']['n']})",
           np.array([det["maps"][L.METHODS[2]].get(int(x), -1) for x in det["preds"][L.METHODS[2]]]), p[seed])]
fig, axes = plt.subplots(3, 1, figsize=(13, 8.2), sharex=True, facecolor="white")
for ax, (title, lab, sc) in zip(axes, panels):
    edges = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, len(lab)]
    for a, b in zip(edges[:-1], edges[1:]):
        ax.axvspan(L.TE_ENDS[a], L.TE_ENDS[b - 1] + 1, color=COL[int(lab[a])], lw=0)
    ax.plot(L.TE_ENDS, price[L.TE_ENDS], color="#1a1a1a", lw=1.0)
    ax.set_xlim(L.TE_ENDS[0], L.TE_ENDS[-1] + 1)
    ax.set_title(title if sc is None else f"{title}    ARI = {sc:.2f}", loc="left", fontsize=13, fontweight="bold")
    ax.set_ylabel("Price", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[-1].set_xlabel("Trading day (test period; models fitted on days 0–999 only)", fontsize=11)
fig.legend(handles=[Patch(color=COL[k], label=NAMES[k]) for k in (1, 2, 3)], loc="lower center", ncol=3, frameon=False, fontsize=11)
fig.suptitle(f"Out-of-sample regime detection, representative series ({EXP_SHORT[exp]}, seed {seed})",
             x=0.065, ha="left", fontsize=16, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
for ext in ("png", "pdf"):
    fig.savefig(f"{F}/4_representative_series.{ext}", dpi=300, facecolor="white")
plt.close(fig)

# ------------------------------------------------------------------ 5. full-sample vs out-of-sample
paper = {"Ours, t = 100": 0.46, "Prakash et al. (k = 3)": 0.42, "k-means, volatility": 0.34, "k-means, vol + skew + kurtosis": 0.21}
fmap = {"Ours, t = 100": "Ours, t = 100", "Ours, t = 500": "Ours, t = 500", "Prakash et al. (k = 3)": "Prakash et al. (k = 3, hindsight)",
        "k-means, volatility": "k-means, volatility", "k-means, vol + skew + kurtosis": "k-means, vol + skew + kurtosis"}
fagg = full.groupby("method").mean(numeric_only=True)
rows_c, cells = [], []
for m, fm in fmap.items():
    fs, oos = fagg.loc[fm, "ARI all (test days)"], agg.loc[m, "ARI all"]
    rows_c.append({"method": m, "paper (full sample, all days)": paper.get(m, np.nan),
                   "re-run full sample, all days": fagg.loc[fm, "ARI all (all days)"],
                   "full sample, test days": fs, "out of sample, test days": oos, "change": oos - fs,
                   "clean: full sample, test days": fagg.loc[fm, "ARI clean (test days)"], "clean: out of sample": agg.loc[m, "ARI clean"]})
    cells.append([m, f"{paper[m]:.2f}" if m in paper else "—", f"{fs:.3f}", f"{oos:.3f}", f"{oos - fs:+.3f}"])
comp = pd.DataFrame(rows_c).set_index("method")
comp.to_csv(f"{R}/fullsample_vs_oos.csv")
table_png(f"{F}/5_fullsample_vs_oos_table", "All-days ARI: full-sample fit vs fully out-of-sample",
          ["Method", "Paper", "Full sample", "Out of sample", "Change"], cells, [4.0, 1.2, 1.7, 1.9, 1.4],
          note="Full sample and out of sample are scored on the same test days (1000–1999). "
               "Prakash full sample = hindsight segments; out of sample = Section 4 classifier.")

# ------------------------------------------------------------------ per-experiment Wilcoxon summary for the write-up
w = tests[(tests.ours == L.METHODS[0]) & (tests.metric.isin(["ARI all", "ARI clean"]))]
summ = w.pivot_table(index=["vs", "metric"], columns="scope", values=["mean difference (ours - other)", "p"])
summ.to_csv(f"{R}/wilcoxon_summary_ours_t100.csv")
with pd.option_context("display.width", 260, "display.float_format", "{:.3f}".format):
    print(comp.to_string())
    print(w[w.vs.isin(["Prakash et al. (k = 3)", "k-means, volatility", "Prakash et al. (k = 3, extended n)"])]
          .pivot_table(index=["vs", "metric"], columns="scope", values="p").to_string())
    print(w[w.vs.isin(["Prakash et al. (k = 3)"])].pivot_table(index=["metric"], columns="scope", values="mean difference (ours - other)").to_string())
print("saved")
