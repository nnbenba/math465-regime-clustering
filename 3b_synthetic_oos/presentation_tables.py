"""Two slide tables in the presentation style: out-of-sample results and paired Wilcoxon p-values (Ours, t = 500)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

R, F = "results", "figures"
df = pd.read_csv(f"{R}/oos_per_series.csv")
plt.rcParams["font.family"] = ["Arial", "DejaVu Sans"]

ROWS = [("Ours, t = 500", "Ours, t = 500"), ("Ours, t = 100", "Ours, t = 100"),
        ("Prakash et al. (k = 3)", "Prakash et al. (k = 3)"), ("Prakash et al. (eigengap)", "Prakash et al. (eigengap k)"),
        ("k-means, volatility", "k-means, volatility"), ("k-means, vol + skew + kurtosis", "k-means, vol + skew + kurtosis")]
METRICS = [("ARI, all days", "ARI all", "{:.3f}"), ("ARI, clean days", "ARI clean", "{:.3f}"),
           ("Delay (days)", "delay (days)", "{:.1f}"), ("Extra switches", "extra switches", "{:.1f}")]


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


# ------------------------------------------------------------------ results table
agg = df.groupby("method")[[m for _, m, _ in METRICS]].mean()
cells = [[label] + [fmt.format(agg.loc[key, m]) for _, m, fmt in METRICS] for label, key in ROWS]
# Bold: both of ours on ARI (tied, p > 0.5); fastest delay; fewest extra switches among methods that
# detect regimes (the eigengap variant finds a single regime in 50 of 100 series, so it is excluded)
bold = {(0, 1), (1, 1), (0, 2), (1, 2), (2, 3), (1, 4)}
table_png(f"{F}/presentation_results_table", "Synthetic Out-of-Sample Benchmark (100 Held-Out Series)",
          ["Method"] + [h for h, _, _ in METRICS], cells, [4.2, 1.9, 2.1, 1.8, 1.9], bold)

# ------------------------------------------------------------------ p-value table
ours = "Ours, t = 500"
cells, bold = [], set()
for i, (label, key) in enumerate(ROWS[1:]):
    row = [f"vs {label}"]
    for j, (_, m, _) in enumerate(METRICS, 1):
        p = df.pivot_table(index=["experiment", "seed"], columns="method", values=m)
        d = (p[ours] - p[key]).dropna()
        pv = wilcoxon(d).pvalue
        row.append("< 0.001" if pv < 0.001 else f"{pv:.3f}" if pv < 0.1 else f"{pv:.2f}")
        if pv < 0.001:
            bold.add((i, j))
    cells.append(row)
table_png(f"{F}/presentation_pvalues_table", "Paired Wilcoxon Tests: Ours (t = 500) vs Each Method",
          ["Comparison"] + [h for h, _, _ in METRICS], cells, [4.2, 1.9, 2.1, 1.8, 1.9], bold,
          note="Two-sided paired Wilcoxon signed-rank tests over the 100 series. Bold: p < 0.001. "
               "Switches: ours has fewer than Prakash (k = 3); Prakash (eigengap) has fewer than ours.")
print("\n".join(" | ".join(r) for r in cells))


# ------------------------------------------------------------------ combined table: synthetic + S&P 500 out-of-sample columns
sp = pd.read_csv("/Users/nesimbenba/math465_prakash_oos/results/test_results.csv", index_col=0)
SP_KEY = {"Ours, t = 500": "Diffusion map, t = 500", "Ours, t = 100": "Diffusion map, t = 100",
          "Prakash et al. (k = 3)": "Prakash et al. OOS, k=3", "Prakash et al. (eigengap)": "Prakash et al. OOS, eigengap k",
          "k-means, volatility": "k-means, volatility", "k-means, vol + skew + kurtosis": "k-means, vol + skew + kurtosis"}
sp_rows = {lab: sp.loc[[i for i in sp.index if i.startswith(SP_KEY[lab])][0]] for lab, _ in ROWS}
cells = []
for label, key in ROWS:
    s = sp_rows[label]
    cells.append([label] + [fmt.format(agg.loc[key, m]) for _, m, fmt in METRICS]
                 + [f"{s['forward 20-day vol eta2']:.3f}", pd.Timestamp(s["COVID: first day in top regime"]).strftime("%-d %b %Y")])
bold = {(0, 1), (1, 1), (0, 2), (1, 2), (2, 3), (1, 4)}
k3 = {lab: r for lab, r in sp_rows.items() if r["regimes (k)"] == 3}
bold.add(([l for l, _ in ROWS].index(max(k3, key=lambda l: k3[l]["forward 20-day vol eta2"])), 5))
first = min(pd.Timestamp(r["COVID: first day in top regime"]) for r in sp_rows.values())
bold |= {(i, 6) for i, (l, _) in enumerate(ROWS) if pd.Timestamp(sp_rows[l]["COVID: first day in top regime"]) == first}

widths = [3.9, 1.5, 1.7, 1.5, 1.7, 1.6, 1.9]
ROW_H, HEAD_H, GRP_H, PAD, FS = 0.44, 0.5, 0.42, 0.2, 13
W = sum(widths) + 2 * PAD; top = 0.75
note = ("Synthetic: models fitted on days 0–999, scored on 1000–1999. S&P 500: fitted on 2007–2017. "
        "Prakash (eigengap) chose k = 2 on the S&P 500; its η² is not comparable with k = 3 methods.")
H = top + GRP_H + HEAD_H + ROW_H * len(cells) + 0.6
fig = plt.figure(figsize=(W, H), facecolor="white"); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
ax.text(PAD, 0.38, "Out-of-Sample Results: Synthetic Benchmark and S&P 500", fontsize=16, fontweight="bold", va="center")
xs = np.r_[PAD, PAD + np.cumsum(widths)]
put = lambda j, y, s, **kw: ax.text(xs[0] if j == 0 else xs[j + 1] - 0.05, y, s, ha="left" if j == 0 else "right", va="center", **kw)
y = top; ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
for (a, b), lab in [((1, 5), "Synthetic, 100 held-out series"), ((5, 7), "S&P 500 test, 2018–2020")]:
    ax.text((xs[a] + xs[b]) / 2, y + GRP_H / 2, lab, ha="center", va="center", fontsize=FS - 1, fontweight="bold", color="#333333")
    ax.plot([xs[a] + 0.15, xs[b] - 0.05], [y + GRP_H - 0.04] * 2, color="#666666", lw=0.6)
y += GRP_H
for j, h in enumerate(["Method"] + [h for h, _, _ in METRICS] + ["Fwd-vol η²", "COVID flagged"]):
    put(j, y + HEAD_H / 2, h, fontsize=FS - 1, color="#444444")
y += HEAD_H; ax.plot([PAD, W - PAD], [y, y], color="black", lw=0.6)
for i, row in enumerate(cells):
    for j, c in enumerate(row):
        put(j, y + ROW_H / 2, c, fontsize=FS, fontweight="bold" if (i, j) in bold else "normal")
    y += ROW_H
ax.plot([PAD, W - PAD], [y, y], color="black", lw=1.4)
ax.text(PAD, y + 0.33, note, fontsize=10.5, color="#444444", va="center")
for ext in ("png", "pdf"):
    fig.savefig(f"{F}/presentation_combined_table.{ext}", dpi=300, facecolor="white")
plt.close(fig)
print("combined:", *cells, sep="\n")
