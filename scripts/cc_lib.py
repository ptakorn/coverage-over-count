"""Shared code: count-vs-coverage protocol, dispersion indices, synthetic generator."""
import numpy as np, pandas as pd, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
warnings.filterwarnings("ignore")
K_CLUST = 8

# ---------------- synthetic generator ----------------
def generate(C=60, n_train=100, n_test=30, M=4, p_mode=0.3, p_core=0.15, overlap=0.0,
             skew=0.0, V_global=5000, V_core=25, V_mode=25, mean_len=18, seed=0):
    """Mixture-of-modes generator. Each class has a core vocabulary and M modes, each with its own
    vocabulary. A token is drawn from the doc's mode vocab w.p. p_mode, from the class core vocab
    w.p. p_core, otherwise from a Zipfian global vocab. `overlap` = fraction of a class's core vocab
    copied from another class (confusability). `skew` = Zipf exponent of mode popularity (0 = uniform)."""
    r = np.random.RandomState(seed); nid = [0]
    def new_vocab(n):
        v = [f"w{nid[0] + i}" for i in range(n)]; nid[0] += n; return v
    glob = new_vocab(V_global); gp = 1 / np.arange(1, V_global + 1); gp /= gp.sum()
    cores = [new_vocab(V_core) for _ in range(C)]
    if overlap > 0:
        k = int(overlap * V_core)
        for c in range(C):
            o = r.choice([x for x in range(C) if x != c])
            cores[c][:k] = cores[o][V_core - k:]
    modes = [[new_vocab(V_mode) for _ in range(M)] for _ in range(C)]
    mp = 1 / np.arange(1, M + 1) ** skew; mp /= mp.sum()
    def doc(c):
        m = r.choice(M, p=mp); L = r.poisson(mean_len) + 5; u = r.rand(L); out = []
        for x in u:
            if x < p_mode: out.append(modes[c][m][r.randint(V_mode)])
            elif x < p_mode + p_core: out.append(cores[c][r.randint(V_core)])
            else: out.append(glob[r.choice(V_global, p=gp)])
        return " ".join(out), m
    def make(n):
        rows = []
        for c in range(C):
            for _ in range(n):
                t, m = doc(c); rows.append((t, f"c{c:03d}", m))
        return pd.DataFrame(rows, columns=["text", "label", "mode"])
    return make(n_train), make(n_test)

# ---------------- dispersion indices ----------------
def dispersion(tr, classes, seed=0, max_per_class=1000):
    """Label-free (w.r.t. modes) per-class indices, averaged over `classes`.
    ev8   : fraction of within-class TF-IDF variance explained by 8 k-means clusters (multimodality)
    ratio : mean distance of members to own centroid / distance from own centroid to nearest other centroid"""
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = v.fit_transform(tr.text)
    labs = sorted(tr.label.unique()); y = tr.label.values
    cent = np.vstack([np.asarray(X[y == c].mean(0)) for c in labs])
    cn = cent / np.linalg.norm(cent, axis=1, keepdims=True)
    S = cn @ cn.T; np.fill_diagonal(S, -1)
    ev, ra = [], []
    from sklearn.preprocessing import normalize
    rr = np.random.RandomState(seed)
    for c in classes:
        i = labs.index(c); idx = np.where(y == c)[0]
        if len(idx) > max_per_class: idx = rr.choice(idx, max_per_class, replace=False)
        Xc = X[idx]
        mu = np.asarray(Xc.mean(0)).ravel()
        km1 = Xc.multiply(Xc).sum() - Xc.shape[0] * (mu @ mu)
        km8 = KMeans(K_CLUST, n_init=5, random_state=seed).fit(Xc).inertia_
        ev.append(1 - km8 / km1)
        Xn = normalize(Xc)
        intra = 1 - np.asarray(Xn @ cn[i]).ravel().mean(); inter = 1 - S[i].max()
        ra.append(intra / max(inter, 1e-6))
    return float(np.mean(ev)), float(np.mean(ra))

# ---------------- protocol ----------------
def protocol(tr, te, seeds=5, ns=(8, 16), ks=(1, 8, "random"), minor_seed=7, cws=(None,), Xtr=None, Xte=None, minor_pool_min=0):
    """If Xtr/Xte (dense features aligned with tr/te rows) are given, the classifier uses them instead of TF-IDF;
    sample selection (TF-IDF k-means clusters) is identical either way."""
    tr = tr.reset_index(drop=True).copy(); te = te.reset_index(drop=True)
    labs = sorted(tr.label.unique()); r0 = np.random.RandomState(minor_seed)
    if minor_pool_min:  # minority candidates restricted to classes large enough for every sampling scheme
        vc = tr.label.value_counts(); cand = sorted(vc[vc >= minor_pool_min].index)
        MINOR = list(r0.choice(cand, min(len(cand), len(labs) // 3), replace=False))
    else:
        MINOR = list(r0.choice(labs, len(labs) // 3, replace=False))
    maj = tr[~tr.label.isin(MINOR)]; tr["clu"] = -1
    for c in MINOR:
        g = tr[tr.label == c]
        X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(g.text)
        tr.loc[g.index, "clu"] = KMeans(K_CLUST, n_init=10, random_state=0).fit_predict(X)
    def sample(n, k, seed):
        r = np.random.RandomState(seed); parts = []
        for c in MINOR:
            g = tr[tr.label == c]
            if k == "random": parts.append(g.sample(n, random_state=r)); continue
            per = [n // k + (1 if i < n % k else 0) for i in range(k)]
            cs = g.clu.value_counts(); elig = cs[cs >= max(per)].index.values
            if len(elig) < k: return None
            for cl, m in zip(r.choice(elig, k, replace=False), per):
                parts.append(g[g.clu == cl].sample(m, random_state=r))
        return pd.concat(parts)
    def run(train, cw):
        if Xtr is not None:
            from sklearn.linear_model import RidgeClassifier
            m = RidgeClassifier(class_weight=cw).fit(Xtr[train.index.values], train.label); yp = m.predict(Xte)
        else:
            v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            m = LinearSVC(C=1, class_weight=cw).fit(v.fit_transform(train.text), train.label)
            yp = m.predict(v.transform(te.text))
        pc = f1_score(te.label, yp, labels=labs, average=None)
        return pc[[labs.index(c) for c in MINOR]].mean()
    rows = []
    for n in ns:
        for k in ks:
            for seed in range(seeds):
                s = sample(n, k, seed)
                if s is None: continue
                for cw in cws:
                    rows.append(dict(n=n, k=str(k), seed=seed, cw=cw or "none", minority_f1=run(pd.concat([maj, s]), cw)))
    return pd.DataFrame(rows), MINOR

def summarize(res):
    m = res.groupby(["cw", "n", "k"]).minority_f1.mean()
    out = {}
    for cw in res.cw.unique():
        g = lambda n, k: m.get((cw, n, k), np.nan)
        out[cw] = dict(
            f1_16_k1=g(16, "1"), f1_16_k8=g(16, "8"), f1_16_rand=g(16, "random"), f1_8_k8=g(8, "8"),
            gap_k8_k1=g(16, "8") - g(16, "1"),
            cov_vs_random=g(16, "8") - g(16, "random"),
            cov8_vs_count16=g(8, "8") - g(16, "1"))
    return out

def ev8_excess(tr, classes, seed=0, max_per_class=1000):
    """Multimodality beyond what sparsity/length alone produce: ev8(real) - ev8(null), where the null
    shuffles tokens across documents within each class (keeps lengths and class unigram distribution,
    destroys within-document co-occurrence)."""
    r = np.random.RandomState(seed); null = tr.copy()
    for c in classes:
        idx = np.where(null.label.values == c)[0]
        toks = [t.split() for t in null.text.values[idx]]; pool = [w for t in toks for w in t]; r.shuffle(pool)
        out, p = [], 0
        for t in toks: out.append(" ".join(pool[p:p + len(t)])); p += len(t)
        null.iloc[idx, null.columns.get_loc("text")] = out
    e_real, _ = dispersion(tr, classes, seed, max_per_class); e_null, _ = dispersion(null, classes, seed, max_per_class)
    return float(e_real - e_null), float(e_real), float(e_null)

def generate_phrase(C=60, n_train=100, n_test=30, M=4, share=0.0, overlap=0.0, noise=0.3,
                    T=3, tmpl_len=6, V_core=10, V_mode=12, V_slot=500, V_global=5000, keep=0.85, skew=1.0, seed=0):
    """Phrase-level generator. Each class has a core vocab; each of its M modes has a phrase vocab, of which
    a fraction `share` comes from a pool shared by all modes of the class (mode similarity). Each mode has T
    ordered templates of `tmpl_len` mode words + 1 core word + 2 slots. Realization keeps each template word
    w.p. `keep` (else a synonym), fills slots from a Zipfian slot vocab, and inserts Poisson(noise*len)
    Zipfian global filler tokens at random positions. `overlap` = fraction of core vocab copied from another class."""
    r = np.random.RandomState(seed); nid = [0]
    def nv(n):
        v = [f"w{nid[0] + i}" for i in range(n)]; nid[0] += n; return v
    glob = nv(V_global); gp = 1 / np.arange(1, V_global + 1); gp /= gp.sum()
    slot = nv(V_slot); sp = 1 / np.arange(1, V_slot + 1); sp /= sp.sum()
    syn = {}
    def synonyms(w):
        if w not in syn: syn[w] = nv(2)
        return syn[w]
    cores = [nv(V_core) for _ in range(C)]
    if overlap > 0:
        k = int(overlap * V_core)
        for c in range(C):
            o = r.choice([x for x in range(C) if x != c]); cores[c][:k] = cores[o][V_core - k:]
    templates = []
    for c in range(C):
        pool = nv(V_mode); ks = int(round(share * V_mode)); tc = []
        for m in range(M):
            own = nv(V_mode - ks); voc = list(r.choice(pool, ks, replace=False)) + own if ks else own
            tc.append([list(r.choice(voc, tmpl_len, replace=False)) + [cores[c][r.randint(V_core)], "<S>", "<S>"] for _ in range(T)])
        for m in range(M):
            for t in tc[m]: r.shuffle(t)
        templates.append(tc)
    mp = 1 / np.arange(1, M + 1) ** skew; mp /= mp.sum()
    def doc(c):
        m = r.choice(M, p=mp); t = templates[c][m][r.randint(T)]; out = []
        for w in t:
            if w == "<S>": out.append(slot[r.choice(V_slot, p=sp)])
            elif r.rand() < keep: out.append(w)
            else: out.append(synonyms(w)[r.randint(2)])
        for _ in range(r.poisson(noise * len(out))):
            out.insert(r.randint(len(out) + 1), glob[r.choice(V_global, p=gp)])
        return " ".join(out), m
    def make(n):
        rows = [(*doc(c), f"c{c:03d}") for c in range(C) for _ in range(n)]
        return pd.DataFrame([(t, l, m) for t, m, l in rows], columns=["text", "label", "mode"])
    return make(n_train), make(n_test)
