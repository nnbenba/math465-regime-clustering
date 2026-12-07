"""Fully out-of-sample synthetic benchmark on the 100 held-out series, plus a full-sample reference.

Out of sample: every model is fitted on days 0-999 and scored on days 1000-1999 (identical days for every method).
Full-sample reference: the project's original protocol (each model fitted on the whole series), scored on the
same test days, and on all days as in the paper, so the cost of removing look-ahead in fitting can be measured.
"""
import json, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
import oos_lib as L

cfg = json.load(open(f"{L.HERE}/results/prakash_tuning.json"))
N3, NE, NX = cfg["k=3"]["n"], cfg["eigengap"]["n"], cfg["k=3, extended n"]["n"]
ALL_ENDS = np.arange(L.W - 1, L.S.T)
FULL = ["Ours, t = 100", "Ours, t = 500", "Prakash et al. (k = 3, hindsight)", "k-means, volatility",
        "k-means, vol + skew + kurtosis"]


def full_sample(exp, seed):
    """Original protocol: fit on the whole series. ARI on the test days and on all days."""
    r, truth = L.simulate(exp, seed)
    d = L.fit_diffusion(r, ALL_ENDS)
    labs = {FULL[0]: d["train_labels"][100], FULL[1]: d["train_labels"][500],
            FULL[2]: L.fit_prakash(r, 3)["day_labels"][ALL_ENDS],
            FULL[3]: L.fit_kmeans(r, ALL_ENDS, False)["train_labels"], FULL[4]: L.fit_kmeans(r, ALL_ENDS, True)["train_labels"]}
    te = ALL_ENDS >= L.TRAIN
    change = np.r_[0, np.flatnonzero(np.diff(truth)) + 1]
    last = change[np.searchsorted(change, ALL_ENDS, side="right") - 1]
    clean = ALL_ENDS - last >= L.S.WINDOW - 2
    out = []
    for m, l in labs.items():
        l = np.asarray(l)
        out.append({"experiment": exp, "seed": seed, "method": m,
                    "ARI all (test days)": L.ari(truth[ALL_ENDS][te], l[te]),
                    "ARI clean (test days)": L.ari(truth[ALL_ENDS][te & clean], l[te & clean]),
                    "ARI all (all days)": L.ari(truth[ALL_ENDS], l), "ARI clean (all days)": L.ari(truth[ALL_ENDS][clean], l[clean])})
    return out


if __name__ == "__main__":
    t0 = time.time()
    res = Parallel(n_jobs=7)(delayed(L.run_series)(e, s, N3, NE, NX) for e, s in L.HELDOUT)
    df = pd.DataFrame([x for rows, _ in res for x in rows])
    meta = pd.DataFrame([m for _, m in res])
    full = pd.DataFrame([x for rr in Parallel(n_jobs=7)(delayed(full_sample)(e, s) for e, s in L.HELDOUT) for x in rr])
    print(f"ran in {time.time() - t0:.0f}s")
    df.to_csv(f"{L.HERE}/results/oos_per_series.csv", index=False)
    meta.to_csv(f"{L.HERE}/results/series_diversity.csv", index=False)
    full.to_csv(f"{L.HERE}/results/fullsample_per_series.csv", index=False)

    cols = ["ARI all", "ARI clean", "delay (days)", "extra switches"]
    agg = df.groupby("method")[cols].mean().reindex(L.METHODS)
    by_exp = df.pivot_table(index="method", columns="experiment", values="ARI all").reindex(L.METHODS)
    by_exp_all = {c: df.pivot_table(index="method", columns="experiment", values=c).reindex(L.METHODS) for c in cols}
    agg.to_csv(f"{L.HERE}/results/oos_aggregate.csv")
    pd.concat(by_exp_all, names=["metric"]).to_csv(f"{L.HERE}/results/oos_by_experiment.csv")

    # Regime diversity: flag, never drop
    meta["flag"] = np.where(meta["train regimes"] < 3, "training lacks a regime",
                   np.where(meta["test regimes"] < 3, "test lacks a regime",
                   np.where(meta["min train days in a regime"] < 60, "a regime has < 60 training days", "")))
    flagged = meta[meta["flag"] != ""]
    ok_seeds = set(meta.loc[meta["train regimes"] == 3, "seed"])
    agg_ok = df[df.seed.isin(ok_seeds)].groupby("method")[cols].mean().reindex(L.METHODS)
    agg_ok.to_csv(f"{L.HERE}/results/oos_aggregate_all3_regimes_in_training.csv")

    # Paired Wilcoxon signed-rank tests: each of our configurations minus each other method
    tests = []
    for ours in L.METHODS[:2]:
        for other in L.METHODS:
            if other == ours:
                continue
            for scope, sub in [("All 100", df)] + list(df.groupby("experiment")):
                p = sub.pivot_table(index="seed", columns="method", values=cols)
                for c in cols:
                    diff = (p[c][ours] - p[c][other]).dropna()
                    try:
                        pv = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                    except ValueError:
                        pv = np.nan
                    tests.append({"ours": ours, "vs": other, "scope": scope, "metric": c,
                                  "mean difference (ours - other)": diff.mean(), "p": pv, "n": len(diff)})
    tests = pd.DataFrame(tests)
    tests.to_csv(f"{L.HERE}/results/wilcoxon.csv", index=False)

    fagg = full.groupby("method").mean(numeric_only=True).drop(columns="seed").reindex(FULL)
    fexp = full.pivot_table(index="method", columns="experiment", values="ARI all (test days)").reindex(FULL)
    fagg.to_csv(f"{L.HERE}/results/fullsample_aggregate.csv")
    fexp.to_csv(f"{L.HERE}/results/fullsample_by_experiment_test_days.csv")

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print("\n===== OUT OF SAMPLE, 100 series =====\n", agg.to_string())
        print("\n===== ARI all by experiment =====\n", by_exp.to_string())
        print("\n===== same, only series with all 3 regimes in training (%d) =====\n" % len(ok_seeds), agg_ok.to_string())
        print("\n===== FULL-SAMPLE reference =====\n", fagg.to_string())
        print("\n===== full-sample ARI on test days by experiment =====\n", fexp.to_string())
        print("\n===== flagged series =====\n", flagged.to_string(index=False))
        print("\ntraining regimes:", meta["train regimes"].value_counts().to_dict(), "| test regimes:", meta["test regimes"].value_counts().to_dict())
        print("Prakash training segments (median, min, max):", meta["Prakash train segments"].median(), meta["Prakash train segments"].min(), meta["Prakash train segments"].max())
        print("Prakash eigengap k:", meta["Prakash eigengap k"].value_counts().sort_index().to_dict())
        print("\n===== Wilcoxon, ours t=100, all 100 series =====")
        print(tests[(tests.ours == L.METHODS[0]) & (tests.scope == "All 100")].pivot(index="vs", columns="metric", values=["mean difference (ours - other)", "p"]).to_string())
