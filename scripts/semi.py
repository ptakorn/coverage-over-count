"""Semi-synthetic grid: super-classes built from M real intents.
grouping = 'random' (modes likely distinct) or 'similar' (M mutually nearest intents by TF-IDF centroid).
Usage: python3 -I semi.py <shard> <nshards> <out_csv>"""
import sys, json, itertools, time; sys.path.insert(0, "./scripts")
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from cc_lib import protocol, summarize, dispersion, ev8_excess
D = "./pubdata/"

def load(name):
    if name == "clinc150":
        d = json.load(open(D + "data_full.json"))
        return pd.DataFrame(d["train"], columns=["text", "label"]), pd.DataFrame(d["test"], columns=["text", "label"])
    tr = pd.read_csv(D + "train.csv").rename(columns={"category": "label"}); te = pd.read_csv(D + "test.csv").rename(columns={"category": "label"})
    return tr, te

def grouping(tr, M, how, seed):
    labs = sorted(tr.label.unique()); r = np.random.RandomState(seed)
    if M == 1: return {l: l for l in labs}
    usable = len(labs) - len(labs) % M
    if how == "random":
        p = list(r.permutation(labs)[:usable]); return {l: f"G{i // M:03d}" for i, l in enumerate(p)}
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True); X = v.fit_transform(tr.text); y = tr.label.values
    C = np.vstack([np.asarray(X[y == l].mean(0)) for l in labs]); C /= np.linalg.norm(C, axis=1, keepdims=True)
    S = C @ C.T; un = set(range(len(labs))); mp = {}; gi = 0
    order = r.permutation(len(labs))
    for i in order:
        if i not in un or len(un) < M: continue
        cand = sorted(un - {i}, key=lambda j: -S[i, j])[: M - 1]
        for j in [i] + cand: mp[labs[j]] = f"G{gi:03d}"; un.discard(j)
        gi += 1
    return mp

cfgs = [(ds, M, how, gs) for ds in ["clinc150", "banking77"] for M in [1, 2, 4, 8]
        for how in (["none"] if M == 1 else ["random", "similar"]) for gs in ([0] if M == 1 else [0, 1])]
shard, ns, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rows = []
for i, (ds, M, how, gs) in enumerate(cfgs):
    if i % ns != shard: continue
    t = time.time(); tr, te = load(ds); mp = grouping(tr, M, how, gs)
    tr = tr[tr.label.isin(mp)].assign(label=lambda d: d.label.map(mp)); te = te[te.label.isin(mp)].assign(label=lambda d: d.label.map(mp))
    res, minor = protocol(tr, te); ev, ra = dispersion(tr, minor); ex, _, en = ev8_excess(tr, minor)
    rows.append(dict(cfg=i, dataset=ds, M=M, grouping=how, gseed=gs, n_classes=tr.label.nunique(), ev8=ev, ev8_null=en, ev8_excess=ex, ratio=ra, **summarize(res)["none"]))
    pd.DataFrame(rows).to_csv(out, index=False); print(i, ds, M, how, gs, round(time.time() - t), "s", flush=True)
print("n_cfgs", len(cfgs))
