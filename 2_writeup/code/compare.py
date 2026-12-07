import runpy, numpy as np, pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.preprocessing import StandardScaler
g = runpy.run_path("/Users/nesimbenba/math465proj.py")
r, idx, labs = g["window_returns"], g["windows"].index, g["cluster_labels"]
feat = pd.DataFrame({"vol": r.std(axis=1, ddof=1), "skew": skew(r, axis=1), "kurt": kurtosis(r, axis=1)}, index=idx)
raw = KMeans(3, n_init=20, random_state=0).fit_predict(StandardScaler().fit_transform(feat))
rank = feat.vol.groupby(raw).mean().sort_values().index
vsk = pd.Series(raw, index=idx).map({o: n for n, o in enumerate(rank, 1)})
methods = {"vol only": g["baseline_labels"], "vol+skew+kurt": vsk, **{f"diffusion t={t}": labs[t] for t in g["T_VALUES"]}}
print("\n===== RESULTS =====")
print("Leading eigenvalues:", g["lambdas"][:5].round(4))
crises = {"GFC Sep08-Mar09": ("2008-09-15", "2009-03-31"), "Aug 2011": ("2011-08-01", "2011-10-31"), "COVID Mar-Apr20": ("2020-03-01", "2020-04-30")}
for name, l in methods.items():
    print(f"\n--- {name} ---")
    s = feat.groupby(l).agg(n=("vol", "size"), vol=("vol", "mean"), skew=("skew", "mean"), kurt=("kurt", "mean"))
    s["vol"] = (s.vol * 100).round(2).astype(str) + "%"
    print(s.round(2).to_string())
    print("regime switches:", int((l != l.shift()).sum() - 1),
          "| share in top cluster:", {c: round((l.loc[a:b] == 3).mean(), 2) for c, (a, b) in crises.items()})
names = list(methods)
print("\nPairwise ARI")
print(pd.DataFrame([[ari(methods[a], methods[b]) for b in names] for a in names], index=names, columns=names).round(3).to_string())
