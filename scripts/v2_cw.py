"""Protocol v2: final main experiment.
- Minority classes are drawn only from classes where every sampling scheme is feasible.
- k in {1, 2, 4, 8, random}, n in {8, 16}; 10 minority draws x 3 sampling seeds.
- Clusters from TF-IDF k-means or from mE5-embedding k-means (cluster basis).
- Representations: TF-IDF + LinearSVC (as in the draft), and four dense features with one classifier
  (balanced ridge): TF-IDF->SVD(768), XLM-R, mE5 (+ WangchanBERTa for Thai if cached).
Usage: python3 -I v2.py <dataset> <cluster_basis: tfidf|me5> <out_csv>"""
# Set CW=none to train without class weights.
import sys, os, json, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
sys.path.insert(0, "./scripts")
D = "./pubdata/"; C = "./emb_cache/"
name, basis, out = sys.argv[1], sys.argv[2], sys.argv[3]
CW = None if os.environ.get("CW", "balanced") == "none" else "balanced"
NS, KS, DRAWS, SEEDS, K_CLUST = (8, 16), (1, 2, 4, 8, "random"), 10, 3, 8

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
labs = sorted(tr.label.unique()); yte = te.label.values
feats = {}
for f in ["xlmr", "me5", "wcb"]:
    if os.path.exists(C + f"{name}_{f}_train.npy"):
        feats[f] = (np.load(C + f"{name}_{f}_train.npy"), np.load(C + f"{name}_{f}_test.npy"))
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); Xtr_s = vec.fit_transform(tr.text); Xte_s = vec.transform(te.text)
svd = TruncatedSVD(768, random_state=0).fit(Xtr_s)
def l2(a): return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
feats["svd"] = (l2(svd.transform(Xtr_s)), l2(svd.transform(Xte_s)))
print(name, basis, "features", list(feats), flush=True)

# clusters per class (all classes, so any class can be a minority)
clu = np.full(len(tr), -1)
for c in labs:
    idx = np.where(tr.label.values == c)[0]
    X = feats["me5"][0][idx] if basis == "me5" else TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(tr.text.values[idx])
    clu[idx] = KMeans(K_CLUST, n_init=10, random_state=0).fit_predict(X)
# feasibility: k=1 needs one cluster >= 16; k=8 needs 8 clusters >= 2
feasible = []
for c in labs:
    cs = pd.Series(clu[tr.label.values == c]).value_counts()
    if cs.max() >= max(NS) and (cs >= 2).sum() >= 8 and (cs >= 4).sum() >= 4 and (cs >= 8).sum() >= 2: feasible.append(c)
n_minor = min(len(feasible), len(labs) // 3)
print("feasible minority candidates", len(feasible), "of", len(labs), "-> minority per draw", n_minor, flush=True)

def sample(minor, n, k, seed):
    r = np.random.RandomState(seed); idx = []
    for c in minor:
        ci = np.where(tr.label.values == c)[0]
        if k == "random": idx += list(r.choice(ci, n, replace=False)); continue
        per = [n // k + (1 if i < n % k else 0) for i in range(k)]
        cs = pd.Series(clu[ci]).value_counts(); elig = cs[cs >= max(per)].index.values
        for cl, m in zip(r.choice(elig, k, replace=False), per):
            idx += list(r.choice(ci[clu[ci] == cl], m, replace=False))
    return np.array(idx)

def minority_f1(yp, minor):
    pc = f1_score(yte, yp, labels=labs, average=None); return float(np.mean([pc[labs.index(c)] for c in minor]))

rows = []; t0 = time.time()
for draw in range(DRAWS):
    minor = list(np.random.RandomState(1000 + draw).choice(feasible, n_minor, replace=False))
    maj = np.where(~tr.label.isin(minor).values)[0]
    for n in NS:
        for k in KS:
            for seed in range(SEEDS):
                tri = np.concatenate([maj, sample(minor, n, k, 10 * draw + seed)]); y = tr.label.values[tri]
                m = LinearSVC(C=1, class_weight=CW).fit(Xtr_s[tri], y)
                rows.append(dict(draw=draw, n=n, k=str(k), seed=seed, rep="tfidf_svc", f1=minority_f1(m.predict(Xte_s), minor)))
                for f, (A, B) in feats.items():
                    m = RidgeClassifier(class_weight=CW).fit(A[tri], y)
                    rows.append(dict(draw=draw, n=n, k=str(k), seed=seed, rep=f + "_ridge", f1=minority_f1(m.predict(B), minor)))
    pd.DataFrame(rows).assign(dataset=name, basis=basis).to_csv(out, index=False)
    print("draw", draw, round(time.time() - t0), "s", flush=True)
