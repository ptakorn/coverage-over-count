"""Oversampling versus coverage: does rebalancing close the concentration gap?
Same minority draws, clusters, and selected samples as the main experiment (v2.py, lexical clusters).
Each minority class is brought to the mean majority-class size by one of:
  none   - no rebalancing (no class weights)
  cw     - balanced class weights
  ros    - random oversampling (duplicates)
  smote  - SMOTE (k=5) in the classifier's feature space (sparse TF-IDF for the SVM, mE5 for ridge)
  eda    - EDA-style text perturbation (random swap or random deletion, alpha = 0.1); TF-IDF + SVM only,
           because new texts would need re-embedding for the encoder
Representations: TF-IDF + LinearSVC and mE5 + ridge. k in {1, 8, random}, n in {8, 16}; 10 draws x 3 seeds.
Usage: python3 -I v2_os.py <dataset> <out_csv>"""
import sys, os, json, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
D = "./pubdata/"; C = "./emb_cache/"
name, out = sys.argv[1], sys.argv[2]
NS, KS, DRAWS, SEEDS, K_CLUST = (8, 16), (1, 8, "random"), int(os.environ.get("DRAWS", 10)), 3, 8

def load(name):
    if name == "clinc150":
        d = json.load(open(D + "data_full.json"))
        return pd.DataFrame(d["train"], columns=["text", "label"]), pd.DataFrame(d["test"], columns=["text", "label"])
    if name == "banking77":
        return (pd.read_csv(D + "train.csv").rename(columns={"category": "label"}),
                pd.read_csv(D + "test.csv").rename(columns={"category": "label"}))
    from pythainlp.tokenize import word_tokenize
    tok = lambda s: " ".join(t for t in word_tokenize(s, engine="newmm") if t.strip())
    def rd(f):
        x = pd.read_parquet(D + f"massive/th_{f}.parquet"); return pd.DataFrame(dict(raw=x["utt"], label=x["intent"].astype(str)))
    tr, te = rd("train"), rd("test"); vc = tr.label.value_counts(); keep = vc[vc >= 40].index
    tr, te = tr[tr.label.isin(keep)].reset_index(drop=True), te[te.label.isin(keep)].reset_index(drop=True)
    tr["text"] = tr.raw.map(tok); te["text"] = te.raw.map(tok); return tr, te

tr, te = load(name); tr = tr.reset_index(drop=True); te = te.reset_index(drop=True)
labs = sorted(tr.label.unique()); yte = te.label.values; ytr = tr.label.values
E_tr, E_te = np.load(C + f"{name}_me5_train.npy"), np.load(C + f"{name}_me5_test.npy")
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); Xtr_s = vec.fit_transform(tr.text); Xte_s = vec.transform(te.text)

# lexical clusters and feasibility, identical to v2.py with basis = tfidf
clu = np.full(len(tr), -1)
for c in labs:
    idx = np.where(ytr == c)[0]
    clu[idx] = KMeans(K_CLUST, n_init=10, random_state=0).fit_predict(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(tr.text.values[idx]))
feasible = []
for c in labs:
    cs = pd.Series(clu[ytr == c]).value_counts()
    if cs.max() >= max(NS) and (cs >= 2).sum() >= 8 and (cs >= 4).sum() >= 4 and (cs >= 8).sum() >= 2: feasible.append(c)
n_minor = min(len(feasible), len(labs) // 3)

def sample(minor, n, k, seed):  # identical to v2.py
    r = np.random.RandomState(seed); idx = []
    for c in minor:
        ci = np.where(ytr == c)[0]
        if k == "random": idx += list(r.choice(ci, n, replace=False)); continue
        per = [n // k + (1 if i < n % k else 0) for i in range(k)]
        cs = pd.Series(clu[ci]).value_counts(); elig = cs[cs >= max(per)].index.values
        for cl, m in zip(r.choice(elig, k, replace=False), per):
            idx += list(r.choice(ci[clu[ci] == cl], m, replace=False))
    return np.array(idx)

def eda(text, r, alpha=0.1):
    w = text.split()
    if len(w) < 2: return text
    m = max(1, int(round(alpha * len(w))))
    if r.rand() < 0.5:  # random swap
        for _ in range(m):
            i, j = r.choice(len(w), 2, replace=False); w[i], w[j] = w[j], w[i]
    else:  # random deletion, keep at least one token
        keep = r.rand(len(w)) >= alpha
        if keep.sum() == 0: keep[r.randint(len(w))] = True
        w = [t for t, kp in zip(w, keep) if kp]
    return " ".join(w)

def minority_f1(yp, minor):
    pc = f1_score(yte, yp, labels=labs, average=None); return float(np.mean([pc[labs.index(c)] for c in minor]))

rows = []; t0 = time.time()
for draw in range(DRAWS):
    minor = list(np.random.RandomState(1000 + draw).choice(feasible, n_minor, replace=False))
    maj = np.where(~tr.label.isin(minor).values)[0]
    target = int(round(pd.Series(ytr[maj]).value_counts().mean()))
    for n in NS:
        for k in KS:
            for seed in range(SEEDS):
                sel = sample(minor, n, k, 10 * draw + seed); tri = np.concatenate([maj, sel]); y = ytr[tri]
                r = np.random.RandomState(7 + 100 * draw + seed)
                extra = np.concatenate([r.choice(sel[ytr[sel] == c], target - n, replace=True) for c in minor])
                strat = {c: target for c in minor}
                res = {}
                # TF-IDF + SVM
                res[("tfidf_svc", "none")] = LinearSVC(C=1).fit(Xtr_s[tri], y).predict(Xte_s)
                res[("tfidf_svc", "cw")] = LinearSVC(C=1, class_weight="balanced").fit(Xtr_s[tri], y).predict(Xte_s)
                t2 = np.concatenate([tri, extra])
                res[("tfidf_svc", "ros")] = LinearSVC(C=1).fit(Xtr_s[t2], ytr[t2]).predict(Xte_s)
                Xs, ys = SMOTE(sampling_strategy=strat, k_neighbors=5, random_state=seed).fit_resample(Xtr_s[tri], y)
                res[("tfidf_svc", "smote")] = LinearSVC(C=1).fit(Xs, ys).predict(Xte_s)
                aug = vec.transform([eda(tr.text.values[i], r) for i in extra])
                res[("tfidf_svc", "eda")] = LinearSVC(C=1).fit(sparse.vstack([Xtr_s[tri], aug]), np.concatenate([y, ytr[extra]])).predict(Xte_s)
                # mE5 + ridge
                res[("me5_ridge", "none")] = RidgeClassifier().fit(E_tr[tri], y).predict(E_te)
                res[("me5_ridge", "cw")] = RidgeClassifier(class_weight="balanced").fit(E_tr[tri], y).predict(E_te)
                res[("me5_ridge", "ros")] = RidgeClassifier().fit(E_tr[t2], ytr[t2]).predict(E_te)
                Es, ys = SMOTE(sampling_strategy=strat, k_neighbors=5, random_state=seed).fit_resample(E_tr[tri], y)
                res[("me5_ridge", "smote")] = RidgeClassifier().fit(Es, ys).predict(E_te)
                for (rep, meth), yp in res.items():
                    rows.append(dict(draw=draw, n=n, k=str(k), seed=seed, rep=rep, method=meth, target=target, f1=minority_f1(yp, minor)))
    pd.DataFrame(rows).assign(dataset=name).to_csv(out, index=False)
    print("draw", draw, "target", target, round(time.time() - t0), "s", flush=True)
