"""Tune Prakash et al.'s window length n (published range 20-30) on the 40 separate tuning series only.

Same split as the benchmark (fit on days 0-999, classify days 1000-1999), same objective as the project's own
tuning of h and alpha: mean all-days ARI over the tuning series (ties: clean-days ARI). Done separately for
k = 3 and for eigengap k. The 100 held-out series are not touched.
"""
import json
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import oos_lib as L


def run(exp, seed):
    r, truth = L.simulate(exp, seed)
    out = []
    for name, k in [("k=3", 3), ("eigengap", None)]:
        m = L.fit_prakash(r[:L.TRAIN], k)
        mp = L.train_mapping(m["day_labels"][L.TR_ENDS], truth[L.TR_ENDS])
        for n in L.N_GRID:
            out.append({"experiment": exp, "seed": seed, "k option": name, "n": n,
                        **L.score(truth, L.TE_ENDS, L.predict_prakash(m, r, L.TE_ENDS, n), mp)})
        if k == 3:   # sensitivity: n beyond the published range, up to our 59-return window
            for n in L.N_GRID_EXT:
                out.append({"experiment": exp, "seed": seed, "k option": "k=3, extended n", "n": n,
                            **L.score(truth, L.TE_ENDS, L.predict_prakash(m, r, L.TE_ENDS, n), mp)})
    return out


if __name__ == "__main__":
    df = pd.DataFrame([x for rr in Parallel(n_jobs=7)(delayed(run)(e, s) for e, s in L.TUNING) for x in rr])
    df.to_csv(f"{L.HERE}/results/prakash_tuning_grid.csv", index=False)
    per = df.groupby(["k option", "n"])[["ARI all", "ARI clean", "delay (days)", "extra switches"]].mean()
    chosen = {}
    ext = per.loc["k=3, extended n"]
    per = pd.concat([per, pd.concat({"k=3, extended n": pd.concat([per.loc["k=3"], ext])}, names=["k option", "n"])])
    per = per[~per.index.duplicated(keep="last")].sort_index()
    for k in ("k=3", "eigengap", "k=3, extended n"):
        best = per.loc[k].sort_values(["ARI all", "ARI clean"], ascending=False).index[0]
        chosen[k] = {"n": int(best), **{c: round(float(per.loc[(k, best), c]), 4) for c in per.columns}}
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(per.to_string())
    print("chosen:", chosen)
    json.dump(chosen, open(f"{L.HERE}/results/prakash_tuning.json", "w"), indent=2)
