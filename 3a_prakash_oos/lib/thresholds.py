import numpy as np, time
from mood import mood_max
ALPHA, N_SIM, CHUNK = 1e-4, 200_000, 10_000
grid = np.unique(np.r_[np.arange(30, 100, 5), np.arange(100, 300, 20), np.arange(300, 1000, 50), np.arange(1000, 2601, 200)])
rng = np.random.default_rng(0)
out = []
for t in grid:
    t0 = time.time()
    stats = np.concatenate([mood_max(rng.random((CHUNK, t)))[0] for _ in range(N_SIM // CHUNK)])
    out.append((t, np.quantile(stats, 1 - ALPHA), np.quantile(stats, 0.999)))
    print(t, round(out[-1][1], 3), round(out[-1][2], 3), f"{time.time()-t0:.1f}s", flush=True)
np.save("thresholds.npy", np.array(out))
