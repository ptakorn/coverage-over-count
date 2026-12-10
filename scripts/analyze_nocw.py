"""Summaries, bootstrap CIs over minority draws, and Wilcoxon tests (Holm-corrected) for protocol v2 without class weights (CW=none).
Usage: python3 -I analyze_v2.py"""
import glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = "./results/"
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R + "nocw/v2_nocw_*_tfidf.csv") )], ignore_index=True)
# per draw: mean over seeds
pd_ = df.groupby(["dataset", "basis", "rep", "draw", "n", "k"]).f1.mean().unstack(["n", "k"])
def col(n, k): return pd_[(n, k)]
con = pd.DataFrame({
    "gap": col(16, "8") - col(16, "1"),
    "cov_vs_random": col(16, "8") - col(16, "random"),
    "cov_vs_count": col(8, "8") - col(16, "1"),
})
rng = np.random.RandomState(0)
def boot(x, B=10000):
    x = np.asarray(x); m = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(B)]; return np.percentile(m, [2.5, 97.5])
rows = []
for key, g in con.groupby(level=["dataset", "basis", "rep"]):
    for c in con.columns:
        x = g[c].values; lo, hi = boot(x)
        p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        rows.append(dict(dataset=key[0], basis=key[1], rep=key[2], contrast=c, mean=x.mean(), ci_lo=lo, ci_hi=hi,
                         n_draws=len(x), positive_draws=int((x > 0).sum()), p=p))
res = pd.DataFrame(rows)
# Holm correction within each family = dataset x cluster basis x contrast (across representations)
res["p_holm"] = np.nan
for c, g in res.groupby(["dataset", "basis", "contrast"]):
    order = g.p.sort_values().index; m = len(order); prev = 0
    for i, ix in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * res.at[ix, "p"])); res.at[ix, "p_holm"] = adj; prev = adj
res.to_csv(R + "nocw/nocw_contrasts.csv", index=False)
lv = df.groupby(["dataset", "basis", "rep", "n", "k"]).f1.mean().unstack(["n", "k"])
lv.to_csv(R + "nocw/nocw_levels.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(res.round(3).to_string(index=False))
print(lv.round(3).to_string())
