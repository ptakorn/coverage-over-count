"""Bootstrap CIs over draws and Holm-corrected Wilcoxon tests for the oversampling experiment (v2_os.py).
Contrasts per dataset x representation x rebalancing method:
  gap            F1(16, k8) - F1(16, k1)
  cov_vs_count   F1(8, k8)  - F1(16, k1)
  cov_vs_random  F1(16, k8) - F1(16, random)
  k1_vs_cw       F1(16, k1 | method) - F1(16, k1 | class weights): does the method help a concentrated sample more than weighting?
  gap_vs_cw      gap(method) - gap(class weights): does the method shrink the gap relative to weighting?
Usage: python3 -I analyze_os.py"""
import glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = "./results/os/"
df = pd.concat([pd.read_csv(f) for f in [R + f"os_{d}.csv" for d in ("clinc150", "banking77", "massive_th")]], ignore_index=True)
w = df.groupby(["dataset", "rep", "method", "draw", "n", "k"]).f1.mean().unstack(["n", "k"])
c = lambda n, k: w[(n, k)]
con = pd.DataFrame({"gap": c(16, "8") - c(16, "1"), "cov_vs_count": c(8, "8") - c(16, "1"),
                    "cov_vs_random": c(16, "8") - c(16, "random")})
cw = con.xs("cw", level="method"); k1cw = c(16, "1").xs("cw", level="method")
con["gap_vs_cw"] = con.gap - cw.gap.reindex(con.index.droplevel("method")).values
con["k1_vs_cw"] = c(16, "1") - k1cw.reindex(con.index.droplevel("method")).values
rng = np.random.RandomState(0)
def boot(x, B=10000):
    m = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(B)]; return np.percentile(m, [2.5, 97.5])
rows = []
for key, g in con.groupby(level=["dataset", "rep", "method"]):
    for col in con.columns:
        if key[2] == "cw" and col in ("gap_vs_cw", "k1_vs_cw"): continue
        x = g[col].values; lo, hi = boot(x)
        p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
        rows.append(dict(dataset=key[0], rep=key[1], method=key[2], contrast=col, mean=x.mean(), ci_lo=lo, ci_hi=hi,
                         positive_draws=int((x > 0).sum()), p=p))
res = pd.DataFrame(rows); res["p_holm"] = np.nan
for _, g in res.groupby(["dataset", "rep", "contrast"]):  # family: methods within dataset x representation x contrast
    order = g.p.sort_values().index; m = len(order); prev = 0
    for i, ix in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * res.at[ix, "p"])); res.at[ix, "p_holm"] = adj; prev = adj
res.to_csv(R + "os_contrasts.csv", index=False)
lv = df.groupby(["dataset", "rep", "method", "n", "k"]).f1.mean().unstack(["n", "k"]); lv.to_csv(R + "os_levels.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(lv.round(3).to_string()); print(res.round(3).to_string(index=False))
# Substitution: F1(16, k1 | method) - F1(8, k8 | class weights), paired by draw (Table "Rebalancing a concentrated sample")
sub = []
for (ds, rep, meth), g in w.groupby(level=["dataset", "rep", "method"]):
    if meth in ("cw", "none"): continue
    x = (g[(16, "1")].droplevel(["dataset", "rep", "method"]) - w.loc[(ds, rep, "cw")][(8, "8")]).values
    lo, hi = boot(x); sub.append(dict(dataset=ds, rep=rep, method=meth, mean=x.mean(), ci_lo=lo, ci_hi=hi,
                                    negative_draws=int((x < 0).sum()), p=wilcoxon(x).pvalue))
sub = pd.DataFrame(sub); sub["p_holm"] = np.nan
for _, g in sub.groupby(["dataset"]):
    order = g.p.sort_values().index; m = len(order); prev = 0
    for i, ix in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * sub.at[ix, "p"])); sub.at[ix, "p_holm"] = adj; prev = adj
sub.to_csv(R + "os_substitution.csv", index=False); print(sub.round(3).to_string(index=False))
