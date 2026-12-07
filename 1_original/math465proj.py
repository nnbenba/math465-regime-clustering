import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

# end is exclusive, so 2021-01-01 includes the last trading day of 2020
sp500 = yf.download(
    "^GSPC",
    start="2007-01-01",
    end="2021-01-01",
    auto_adjust=False,
    multi_level_index=False,
)

# yfinance returns an empty table instead of raising when a download fails
if sp500.empty:
    raise RuntimeError("No data returned for ^GSPC; see the yfinance message above")

print(sp500.shape)
print(sp500.head())
print(sp500.tail())

close = sp500["Close"]

WINDOW = 60

# One row per window: the row labeled t holds the closes for trading days t-59 through t
windows = pd.DataFrame(
    np.lib.stride_tricks.sliding_window_view(close.to_numpy(), WINDOW),
    index=close.index[WINDOW - 1:],
    columns=[f"t-{lag}" if lag else "t" for lag in range(WINDOW - 1, -1, -1)],
)

print(windows.shape)
print(windows.iloc[:3, [0, 1, -2, -1]])


def window_dates(t):
    return close.loc[:t].index[-WINDOW:]


# Too many overlapping windows to draw them all: show one per 252 trading days (about a year)
sample_ends = windows.index[::-252][::-1]
example_t = close.loc["2020"].idxmin()
example_dates = window_dates(example_t)
example = windows.loc[example_t].to_numpy()

fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(10, 9), facecolor="#fcfcfb", height_ratios=[3, 2])

ax_full.plot(close.index, close, color="#898781", linewidth=0.8, label="Daily close")
for i, t in enumerate(sample_ends):
    ax_full.axvspan(*window_dates(t)[[0, -1]], color="#2a78d6", alpha=0.12, linewidth=0)
    ax_full.plot(
        window_dates(t),
        windows.loc[t],
        color="#2a78d6",
        linewidth=2,
        label="60-day window, one per 252 trading days" if i == 0 else None,
    )
ax_full.scatter(
    sample_ends,
    windows.loc[sample_ends, "t"],
    s=40,
    color="#2a78d6",
    edgecolors="#fcfcfb",
    linewidths=1.5,
    zorder=3,
    label="Trading day t (window end)",
)
ax_full.axvspan(*example_dates[[0, -1]], color="#eb6834", alpha=0.15, linewidth=0)
ax_full.plot(example_dates, example, color="#eb6834", linewidth=2, label=f"Window ending {example_t:%b %d, %Y} (zoomed below)")
ax_full.scatter(example_t, example[-1], s=40, color="#eb6834", edgecolors="#fcfcfb", linewidths=1.5, zorder=3)

ax_full.set_title("S&P 500 close with 60-day windows, 2007–2020", loc="left", fontsize=14, color="#0b0b0b", pad=14)
ax_full.set_ylim(0, close.max() * 1.1)
ax_full.xaxis.set_major_locator(mdates.YearLocator(2))
ax_full.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax_full.margins(x=0.01)
ax_full.legend(loc="upper left", frameon=False, fontsize=9, labelcolor="#52514e")

ax_zoom.plot(example_dates, example, color="#eb6834", linewidth=2)
ax_zoom.scatter(example_dates[[0, -1]], example[[0, -1]], s=40, color="#eb6834", edgecolors="#fcfcfb", linewidths=1.5, zorder=3)
for name, date, price, offset, align in [
    ("t-59", example_dates[0], example[0], (0, 12), "left"),
    ("t", example_dates[-1], example[-1], (0, -32), "right"),
]:
    ax_zoom.annotate(
        f"{name}\n{date:%b %d, %Y}: {price:,.0f}",
        xy=(date, price),
        xytext=offset,
        textcoords="offset points",
        ha=align,
        fontsize=9,
        color="#52514e",
        bbox={"facecolor": "#fcfcfb", "edgecolor": "none", "pad": 1.5},
    )

ax_zoom.set_title(f"One window: the 60 trading days ending {example_t:%b %d, %Y}", loc="left", fontsize=12, color="#0b0b0b", pad=12)
ax_zoom.set_ylim(example.min() * 0.85, example.max() * 1.1)
ax_zoom.xaxis.set_major_locator(mdates.MonthLocator())
ax_zoom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax_zoom.margins(x=0.03)


def style_axis(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#898781", length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")


for ax in (ax_full, ax_zoom):
    style_axis(ax)
    ax.set_ylabel("Close", color="#52514e")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")

fig.tight_layout(h_pad=3)
fig.savefig("sp500_60day_windows.png", dpi=200)

VOL_DAYS = 5

# Calculated inside each window: 60 closes give 59 daily log returns and 55 five-day volatilities
window_returns = np.diff(np.log(windows.to_numpy()), axis=1)
window_vol = np.lib.stride_tricks.sliding_window_view(window_returns, VOL_DAYS, axis=1).std(axis=-1, ddof=1)

# Each row is sorted on its own, smallest to largest, so a column is a rank rather than a date
sorted_returns = pd.DataFrame(
    np.sort(window_returns, axis=1),
    index=windows.index,
    columns=range(1, window_returns.shape[1] + 1),
)
sorted_vol = pd.DataFrame(
    np.sort(window_vol, axis=1),
    index=windows.index,
    columns=range(1, window_vol.shape[1] + 1),
)

print(sorted_returns.shape)
print(sorted_vol.shape)


def pairwise_wasserstein1(sorted_values):
    # For equal-sized samples, W1 is the mean absolute difference between the sorted values
    values = sorted_values.to_numpy()
    distances = np.empty((len(values), len(values)))
    for i, row in enumerate(values):
        distances[i] = np.abs(values - row).mean(axis=1)
    return pd.DataFrame(distances, index=sorted_values.index, columns=sorted_values.index)


# Row and column labels are window end dates, so w1_returns.loc[t1, t2] compares two windows
w1_returns = pairwise_wasserstein1(sorted_returns)
w1_vol = pairwise_wasserstein1(sorted_vol)

print(w1_returns.shape)
print(w1_returns.iloc[:3, :3])
print(w1_vol.shape)
print(w1_vol.iloc[:3, :3])


def affinity_matrix(distances):
    # Self-tuning affinity (Zelnik-Manor and Perona, 2004) with K = ceil(sqrt(m)) (Hassanat et al., 2014)
    values = distances.to_numpy()
    k = int(np.ceil(np.sqrt(len(values))))
    # Position 0 of each sorted row is the window itself, so position k is the Kth nearest neighbour
    sigma = np.sort(values, axis=1)[:, k]
    affinity = np.exp(-(values**2) / np.outer(sigma, sigma))
    return pd.DataFrame(affinity, index=distances.index, columns=distances.columns)


affinity_returns = affinity_matrix(w1_returns)
affinity_vol = affinity_matrix(w1_vol)

print(affinity_returns.shape)
print(affinity_returns.iloc[:3, :3])
print(affinity_vol.shape)
print(affinity_vol.iloc[:3, :3])

# Entrywise product: two windows score high only if both their returns and volatility are similar
affinity_combined = affinity_returns * affinity_vol

print(affinity_combined.shape)
print(affinity_combined.iloc[:3, :3])

# Degree of a window is its row sum, including its own diagonal entry of 1
degrees = affinity_combined.sum(axis=1)
degree_matrix = pd.DataFrame(
    np.diag(degrees.to_numpy()),
    index=affinity_combined.index,
    columns=affinity_combined.columns,
)

# P = D^-1 A: dividing each row by its degree makes the row a probability distribution
transition_matrix = affinity_combined.div(degrees, axis=0)

print(degree_matrix.shape)
print(degree_matrix.iloc[:3, :3])
print(transition_matrix.shape)
print(transition_matrix.iloc[:3, :3])

T_VALUES = [1, 10, 100]
N_COMPONENTS = 3
N_CLUSTERS = 3

# D^-1/2 A D^-1/2 is symmetric and has the same eigenvalues as P, so eigh can be used
sqrt_degrees = np.sqrt(degrees.to_numpy())
eigenvalues, eigenvectors = np.linalg.eigh(affinity_combined.to_numpy() / np.outer(sqrt_degrees, sqrt_degrees))
order = np.argsort(eigenvalues)[::-1]
lambdas = eigenvalues[order]

# Right eigenvectors of P, scaled to have unit norm under the stationary distribution
stationary = degrees.to_numpy() / degrees.sum()
phi = eigenvectors[:, order] / np.sqrt(stationary)[:, None]

print("Largest eigenvalues of P:", lambdas[: N_COMPONENTS + 1].round(6))

# Position 0 is the trivial eigenvector (lambda = 1, phi constant), which carries no information
embeddings = {}
cluster_labels = {}
for t in T_VALUES:
    embeddings[t] = pd.DataFrame(
        lambdas[1 : N_COMPONENTS + 1] ** t * phi[:, 1 : N_COMPONENTS + 1],
        index=windows.index,
        columns=[f"lambda_{i}^t phi_{i}" for i in range(1, N_COMPONENTS + 1)],
    )
    raw_labels = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=0).fit_predict(embeddings[t])

    # K-means numbers are arbitrary: renumber by mean volatility so colors match across panels
    vol_rank = sorted_vol.mean(axis=1).groupby(raw_labels).mean().sort_values().index
    renumber = {old: new for new, old in enumerate(vol_rank, start=1)}
    cluster_labels[t] = pd.Series(raw_labels, index=windows.index).map(renumber)

    print(f"t = {t} cluster sizes:", cluster_labels[t].value_counts().sort_index().to_dict())

# Baseline: k-means on one number per window, the standard deviation of its daily log returns
realized_vol = pd.Series(window_returns.std(axis=1, ddof=1), index=windows.index)
raw_baseline = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=0).fit_predict(realized_vol.to_frame())
vol_rank = realized_vol.groupby(raw_baseline).mean().sort_values().index
baseline_labels = pd.Series(raw_baseline, index=windows.index).map(
    {old: new for new, old in enumerate(vol_rank, start=1)}
)

print("Baseline cluster sizes:", baseline_labels.value_counts().sort_index().to_dict())
for t in T_VALUES:
    print(f"ARI, baseline vs diffusion clusters at t = {t}:", round(adjusted_rand_score(baseline_labels, cluster_labels[t]), 4))

CLUSTER_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}

fig_clusters, axes_clusters = plt.subplots(len(T_VALUES), 1, figsize=(10, 11), facecolor="#fcfcfb", sharex=True)

for ax, t in zip(axes_clusters, T_VALUES):
    style_axis(ax)
    labels = cluster_labels[t]
    ax.plot(close.index, close, color="#c3c2b7", linewidth=0.8, zorder=1)
    for cluster, color in CLUSTER_COLORS.items():
        days = labels.index[labels == cluster]
        mean_vol = sorted_vol.loc[days].to_numpy().mean()
        ax.scatter(
            days,
            close.loc[days],
            s=5,
            color=color,
            linewidths=0,
            zorder=2,
            label=f"Cluster {cluster}: {len(days):,} windows, mean 5-day vol {mean_vol:.2%}",
        )
    ax.set_title(f"t = {t}", loc="left", fontsize=13, color="#0b0b0b", pad=10)
    ax.set_ylabel("Close", color="#52514e")
    ax.set_ylim(0, close.max() * 1.1)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelbottom=True)
    ax.margins(x=0.01)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor="#52514e", markerscale=3)

fig_clusters.suptitle(
    "S&P 500 close colored by diffusion map cluster of the 60-day window ending that day",
    x=0.07,
    ha="left",
    fontsize=13,
    color="#0b0b0b",
)
fig_clusters.tight_layout(h_pad=2.5)
fig_clusters.savefig("sp500_diffusion_clusters.png", dpi=200)


def kmeans_ordered_by_vol(features, volatility):
    # K-means numbers are arbitrary: renumber by mean volatility so colors stay comparable
    raw = KMeans(n_clusters=N_CLUSTERS, n_init=20, random_state=0).fit_predict(features)
    ranked = volatility.groupby(raw).mean().sort_values().index
    return pd.Series(raw, index=volatility.index).map({old: new for new, old in enumerate(ranked, start=1)})


def diffusion_clusters(window_prices):
    # Full pipeline for any set of windows: W1 distances, combined affinity, diffusion map, k-means
    index = window_prices.index
    daily = np.diff(np.log(window_prices.to_numpy()), axis=1)
    rolling = np.lib.stride_tricks.sliding_window_view(daily, VOL_DAYS, axis=1).std(axis=-1, ddof=1)

    combined = affinity_matrix(pairwise_wasserstein1(pd.DataFrame(np.sort(daily, axis=1), index=index))) * affinity_matrix(
        pairwise_wasserstein1(pd.DataFrame(np.sort(rolling, axis=1), index=index))
    )
    degree = combined.sum(axis=1).to_numpy()
    values, vectors = np.linalg.eigh(combined.to_numpy() / np.outer(np.sqrt(degree), np.sqrt(degree)))
    descending = np.argsort(values)[::-1]
    eigvals = values[descending]
    eigvecs = vectors[:, descending] / np.sqrt(degree / degree.sum())[:, None]

    mean_rolling_vol = pd.Series(rolling.mean(axis=1), index=index)
    realized = pd.Series(daily.std(axis=1, ddof=1), index=index)
    labels = {
        t: kmeans_ordered_by_vol(eigvals[1 : N_COMPONENTS + 1] ** t * eigvecs[:, 1 : N_COMPONENTS + 1], mean_rolling_vol)
        for t in T_VALUES
    }
    return {
        "lambdas": eigvals,
        "labels": labels,
        "baseline": kmeans_ordered_by_vol(realized.to_frame(), realized),
        "realized_vol": realized,
        "mean_rolling_vol": mean_rolling_vol,
    }


# Non-overlapping: one window every 60 trading days, counting back from the last day
nonoverlap_windows = windows.iloc[::-WINDOW].iloc[::-1]
nonoverlap = diffusion_clusters(nonoverlap_windows)

print("Non-overlapping windows:", nonoverlap_windows.shape)
print("Largest eigenvalues of P, non-overlapping:", nonoverlap["lambdas"][: N_COMPONENTS + 1].round(6))
for t in T_VALUES:
    labels = nonoverlap["labels"][t]
    print(f"t = {t} non-overlapping cluster sizes:", labels.value_counts().sort_index().to_dict())
    print("  ARI vs volatility baseline:", round(adjusted_rand_score(nonoverlap["baseline"], labels), 4))
    print("  ARI vs overlapping clusters on the same days:", round(adjusted_rand_score(cluster_labels[t].loc[labels.index], labels), 4))

fig_nonoverlap, axes_nonoverlap = plt.subplots(len(T_VALUES), 1, figsize=(10, 11), facecolor="#fcfcfb", sharex=True)

for ax, t in zip(axes_nonoverlap, T_VALUES):
    style_axis(ax)
    labels = nonoverlap["labels"][t]
    ax.plot(close.index, close, color="#c3c2b7", linewidth=0.8, zorder=1)
    for cluster, color in CLUSTER_COLORS.items():
        ends = labels.index[labels == cluster]
        mean_vol = nonoverlap["mean_rolling_vol"].loc[ends].mean()
        for i, end in enumerate(ends):
            ax.plot(
                window_dates(end),
                nonoverlap_windows.loc[end],
                color=color,
                linewidth=2,
                zorder=2,
                label=f"Cluster {cluster}: {len(ends)} windows, mean 5-day vol {mean_vol:.2%}" if i == 0 else None,
            )
    ax.set_title(f"t = {t}", loc="left", fontsize=13, color="#0b0b0b", pad=10)
    ax.set_ylabel("Close", color="#52514e")
    ax.set_ylim(0, close.max() * 1.1)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelbottom=True)
    ax.margins(x=0.01)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor="#52514e")

fig_nonoverlap.suptitle(
    "S&P 500 close colored by diffusion map cluster, non-overlapping 60-day windows",
    x=0.07,
    ha="left",
    fontsize=13,
    color="#0b0b0b",
)
fig_nonoverlap.tight_layout(h_pad=2.5)
fig_nonoverlap.savefig("sp500_diffusion_clusters_nonoverlap.png", dpi=200)

fig_sorted, (ax_returns, ax_vol) = plt.subplots(2, 1, figsize=(10, 9), facecolor="#fcfcfb")

for ax, sorted_values, name in [
    (ax_returns, sorted_returns, "Sorted daily log returns in each 60-day window"),
    (ax_vol, sorted_vol, "Sorted 5-day rolling volatility in each 60-day window"),
]:
    style_axis(ax)
    ax.plot(sorted_values.columns, sorted_values.to_numpy().T, color="#898781", linewidth=0.5, alpha=0.04)
    ax.plot([], [], color="#898781", linewidth=1, label=f"All {len(sorted_values):,} windows")
    ax.plot(sorted_values.columns, sorted_values.median(), color="#2a78d6", linewidth=2, label="Median at each rank")
    ax.plot(
        sorted_values.columns,
        sorted_values.loc[example_t],
        color="#eb6834",
        linewidth=2,
        label=f"Window ending {example_t:%b %d, %Y}",
    )
    ax.set_title(name, loc="left", fontsize=13, color="#0b0b0b", pad=12)
    ax.set_xlabel("Rank within window (1 = smallest)", color="#52514e")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.margins(x=0.01)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor="#52514e")

ax_returns.set_ylabel("Daily log return", color="#52514e")
ax_returns.axhline(0, color="#c3c2b7", linewidth=0.8)
ax_vol.set_ylabel("5-day volatility (daily, not annualized)", color="#52514e")
ax_vol.set_ylim(bottom=0)

fig_sorted.tight_layout(h_pad=3)
fig_sorted.savefig("sp500_sorted_windows.png", dpi=200)

# One window on its own; set example_t above to see a different one
print(sorted_returns.loc[example_t].round(4).to_string())
print(sorted_vol.loc[example_t].round(4).to_string())

fig_example, (ax_example_returns, ax_example_vol) = plt.subplots(2, 1, figsize=(10, 8), facecolor="#fcfcfb")

for ax, sorted_values, name, ylabel, first_offset, last_offset in [
    (ax_example_returns, sorted_returns, "Sorted daily log returns", "Daily log return", (8, 0), (-8, 0)),
    (ax_example_vol, sorted_vol, "Sorted 5-day rolling volatility", "5-day volatility (daily, not annualized)", (0, 12), (0, 12)),
]:
    values = sorted_values.loc[example_t]
    style_axis(ax)
    ax.plot(values.index, values, color="#2a78d6", linewidth=2, marker="o", markersize=5, markeredgecolor="#fcfcfb")
    for rank, offset, align in [(values.index[0], first_offset, "left"), (values.index[-1], last_offset, "right")]:
        ax.annotate(
            f"{values[rank]:.2%}",
            xy=(rank, values[rank]),
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="center",
            fontsize=9,
            color="#52514e",
        )
    ax.set_title(f"{name}, window ending {example_t:%b %d, %Y}", loc="left", fontsize=13, color="#0b0b0b", pad=12)
    ax.set_xlabel("Rank within window (1 = smallest)", color="#52514e")
    ax.set_ylabel(ylabel, color="#52514e")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.margins(x=0.02)

ax_example_returns.axhline(0, color="#c3c2b7", linewidth=0.8)
ax_example_vol.set_ylim(bottom=0)

fig_example.tight_layout(h_pad=3)
fig_example.savefig("sp500_example_window.png", dpi=200)

plt.show()
