"""Section 5.10 numbers: dispersion index of the real corpora and transfer of synthetic-grid models.
1. EV8_excess for each real corpus, averaged over every class drawn as a minority class in the 10 draws of the
   main protocol (lexical clusters), with the token-shuffle null of cc_lib.ev8_excess.
2. Regression models (ordinary least squares and random forest) with inputs (EV8_excess, minority F1 of random
   samples of 16) are fitted on each synthetic grid and asked to predict the concentration gap of the 26
   semi-synthetic configurations and the 3 real corpora (TF-IDF + SVM without class weights, as in Figure 6).
   Reported: Spearman correlation and mean absolute error, against the MAE of predicting the targets' own mean.
Usage: python3 -I synth_transfer.py   (writes results/synth_transfer.csv and results/real_dispersion.csv)"""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "./scripts")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import spearmanr
from cc_lib import ev8_excess
R = "./results/"; D = "./pubdata/"

def load(name):  # as in v2.py
    if name == "clinc150":
        d = json.load(open(D + "data_full.json")); return pd.DataFrame(d["train"], columns=["text", "label"])
    if name == "banking77":
        return pd.read_csv(D + "train.csv").rename(columns={"category": "label"})
    from pythainlp.tokenize import word_tokenize
    x = pd.read_parquet(D + "massive/th_train.parquet"); tr = pd.DataFrame(dict(raw=x["utt"], label=x["intent"].astype(str)))
    vc = tr.label.value_counts(); tr = tr[tr.label.isin(vc[vc >= 40].index)].reset_index(drop=True)
    tr["text"] = tr.raw.map(lambda s: " ".join(t for t in word_tokenize(s, engine="newmm") if t.strip())); return tr

disp = []
for name in ["clinc150", "banking77", "massive_th"]:
    tr = load(name).reset_index(drop=True); labs = sorted(tr.label.unique()); y = tr.label.values
    feasible = []
    for c in labs:  # lexical clusters and eligibility as in v2.py
        idx = np.where(y == c)[0]
        cl = KMeans(8, n_init=10, random_state=0).fit_predict(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(tr.text.values[idx]))
        cs = pd.Series(cl).value_counts()
        if cs.max() >= 16 and (cs >= 2).sum() >= 8 and (cs >= 4).sum() >= 4 and (cs >= 8).sum() >= 2: feasible.append(c)
    n_minor = min(len(feasible), len(labs) // 3)
    drawn = sorted({c for d in range(10) for c in np.random.RandomState(1000 + d).choice(feasible, n_minor, replace=False)})
    ex, er, en = ev8_excess(tr, drawn)
    disp.append(dict(dataset=name, n_classes_drawn=len(drawn), ev8_excess=ex, ev8_real=er, ev8_null=en)); print(disp[-1], flush=True)
disp = pd.DataFrame(disp); disp.to_csv(R + "real_dispersion.csv", index=False)

# targets: semi-synthetic configurations + real corpora (no class weights)
semi = pd.read_csv(R + "semi_all.csv")[["ev8_excess", "f1_16_rand", "gap_k8_k1"]].assign(source="semi")
lv = pd.read_csv(R + "nocw/nocw_levels.csv", header=[0, 1], index_col=[0, 1, 2])
real = []
for name in ["clinc150", "banking77", "massive_th"]:
    row = lv.loc[(name, "tfidf", "tfidf_svc")]
    real.append(dict(ev8_excess=float(disp.set_index("dataset").ev8_excess[name]), f1_16_rand=row[("16", "random")],
                     gap_k8_k1=row[("16", "8")] - row[("16", "1")], source="real:" + name))
T = pd.concat([semi, pd.DataFrame(real)], ignore_index=True)
X_cols = ["ev8_excess", "f1_16_rand"]
base = float(np.abs(T.gap_k8_k1 - T.gap_k8_k1.mean()).mean())
grids = {"token": pd.read_csv(R + "synthetic_grid_all.csv"), "phrase": pd.read_csv(R + "phrase_grid_both.csv")}
rows = []
for gname, g in grids.items():
    g = g[X_cols + ["gap_k8_k1"]].dropna()
    for mname, m in [("ols", LinearRegression()), ("rf", RandomForestRegressor(500, min_samples_leaf=3, random_state=0))]:
        m.fit(g[X_cols], g.gap_k8_k1); p = m.predict(T[X_cols])
        rho = spearmanr(p, T.gap_k8_k1).correlation if np.std(p) > 1e-9 else np.nan
        rows.append(dict(grid=gname, model=mname, n_train=len(g), n_targets=len(T), spearman=rho,
                         mae=float(np.abs(p - T.gap_k8_k1).mean()), mae_mean_baseline=base, pred_sd=float(np.std(p))))
out = pd.DataFrame(rows); out.to_csv(R + "synth_transfer.csv", index=False)
print(out.round(3).to_string(index=False)); print(T.tail(3).round(3).to_string(index=False))
