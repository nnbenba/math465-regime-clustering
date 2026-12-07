import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans
from mood import mood_max
HERE = "/private/tmp/claude-501/-Users-nesimbenba/668c0bd7-fb39-4604-b063-dac61e1a020e/scratchpad/prakash"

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
    if m < max(3, k or 0):
        # Too few segments to build the affinity (K-th neighbour) or to form k clusters:
        # each segment is its own regime (one regime if no change point was found)
        seg_lab = np.arange(m)
        return dict(cps=[returns.index[c] for c in cps], lens=[len(s) for s in segs], lam=np.zeros(m), k_e=m,
                    k=m, seg_labels=seg_lab,
                    labels=pd.Series(np.repeat(seg_lab, [len(s) for s in segs]), index=returns.index))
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
