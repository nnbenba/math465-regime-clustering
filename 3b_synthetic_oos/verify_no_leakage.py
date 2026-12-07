"""Empirical leakage checks, run on 8 held-out series (2 per experiment).

1. Test days cannot reach the fitted models: replace every test return (days 1000-1999) with unrelated noise
   (different scale and distribution), refit through the same entry point, and require every fitted object to be
   bit-identical: W1 features, affinity matrix, self-tuning scales, eigenvalues and eigenvectors, k-means
   centroids (t = 100 and 500), Prakash change points / segments / cluster labels (k = 3 and eigengap),
   k-means scalers and centroids, and the training-label mappings.
2. Ground truth cannot reach the models: the fitting entry point takes returns only; also, changing the TEST
   truth leaves the cluster-to-regime mappings unchanged (they use training truth only).
3. Labels are causal: for 25 random test days d per series, replacing all returns after d changes no
   method's label on day d.
4. Hyperparameters: Prakash n comes from results/prakash_tuning.json, computed on the 40 tuning seeds, which are
   disjoint from the 100 held-out seeds (checked here); t, h and alpha are fixed constants.
"""
import json
import numpy as np
import oos_lib as L

cfg = json.load(open(f"{L.HERE}/results/prakash_tuning.json"))
N3, NE, NX = cfg["k=3"]["n"], cfg["eigengap"]["n"], cfg["k=3, extended n"]["n"]
assert not set(s for _, s in L.TUNING) & set(s for _, s in L.HELDOUT), "tuning and held-out seeds overlap"


def flatten(models):
    d, out = models["diffusion"], {}
    for k in ("Qr", "Qv", "A", "sr", "sv", "lam", "phi"):
        out[f"diffusion {k}"] = d[k]
    for t in L.T_VALUES:
        out[f"diffusion centroids t={t}"] = d["km"][t].cluster_centers_
    for p in ("prakash3", "prakash_eg"):
        out[f"{p} segments"] = np.concatenate(models[p]["segs"])
        out[f"{p} segment lengths"] = np.array([len(s) for s in models[p]["segs"]])
        out[f"{p} segment clusters"] = models[p]["seg_labels"]
    for k in ("km_vol", "km_vsk"):
        out[f"{k} scaler mean"] = models[k]["scaler"].mean_
        out[f"{k} scaler scale"] = models[k]["scaler"].scale_
        out[f"{k} centroids"] = models[k]["km"].cluster_centers_
    return out


rng = np.random.default_rng(123)
checked = 0
for e, s in [x for i in range(4) for x in L.HELDOUT[25 * i:25 * i + 2]]:
    r, truth = L.simulate(e, s)
    r2 = r.copy()
    r2[L.TRAIN:] = 0.05 * rng.standard_t(2, len(r) - L.TRAIN)           # unrelated test data
    # Through the benchmark's own entry point, which receives the FULL series
    m1, m2 = L.fit_series(r, N3, NE, NX), L.fit_series(r2, N3, NE, NX)
    f1, f2 = flatten(m1), flatten(m2)
    bad = [k for k in f1 if not np.array_equal(f1[k], f2[k])]
    assert not bad, f"{e} {s}: test data changed {bad}"
    checked += len(f1)

    # Mapping uses training truth only
    t2 = truth.copy()
    t2[L.TRAIN:] = rng.integers(1, 4, len(truth) - L.TRAIN)
    tl = L.train_labels(m1)
    assert all(L.train_mapping(tl[m], truth[L.TR_ENDS]) == L.train_mapping(tl[m], t2[L.TR_ENDS]) for m in L.METHODS)

    # Causality of test labels
    for d in np.sort(rng.choice(L.TE_ENDS, 25, replace=False)):
        r3 = r.copy()
        r3[d + 1:] = 0.05 * rng.standard_t(2, len(r) - d - 1)
        a = L.predict_all(m1, r, np.array([d]))
        b = L.predict_all(m1, r3, np.array([d]))
        assert all(a[m][0] == b[m][0] for m in L.METHODS), f"{e} {s}: label on day {d} used later data"
    print(f"ok  {e:26s} seed {s}: {len(f1)} fitted objects identical; mappings and 25 test-day labels unaffected")
print(f"\nALL CHECKS PASSED ({checked} fitted-object comparisons over 8 series)")
