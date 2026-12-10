"""Fine-tuning experiment (Banking77, multilingual-E5-small).
Lower 8 of 12 layers frozen (their outputs cached once); top 4 layers + linear head fine-tuned with
class-weighted cross-entropy. Selections are identical to protocol v2 (TF-IDF clusters, draw d, seed 0).
A frozen baseline (same encoder, mean pooling, balanced ridge) is evaluated on the same samples.
Usage: python3 -I ft.py <out_csv> [draws]"""
import sys, copy, time, json, numpy as np, pandas as pd, torch, warnings
warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(2); torch.manual_seed(0)
out = sys.argv[1]; DRAWS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
D = "./pubdata/"; P = "./models/multilingual-e5-small"
N_FROZEN, MAXLEN, EPOCHS, BS = 8, 64, 6, 32
CONDS = [(16, "1"), (16, "8"), (16, "random"), (8, "8")]

tr = pd.read_csv(D + "train.csv").rename(columns={"category": "label"})
te = pd.read_csv(D + "test.csv").rename(columns={"category": "label"})
labs = sorted(tr.label.unique()); L = {c: i for i, c in enumerate(labs)}
ytr = np.array([L[c] for c in tr.label]); yte = np.array([L[c] for c in te.label])

# ---- selection, identical to v2.py with basis = tfidf
K_CLUST, NS = 8, (8, 16)
clu = np.full(len(tr), -1)
for c in labs:
    idx = np.where(tr.label.values == c)[0]
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(tr.text.values[idx])
    clu[idx] = KMeans(K_CLUST, n_init=10, random_state=0).fit_predict(X)
feasible = []
for c in labs:
    cs = pd.Series(clu[tr.label.values == c]).value_counts()
    if cs.max() >= max(NS) and (cs >= 2).sum() >= 8 and (cs >= 4).sum() >= 4 and (cs >= 8).sum() >= 2: feasible.append(c)
n_minor = min(len(feasible), len(labs) // 3)
def sample(minor, n, k, seed):
    r = np.random.RandomState(seed); idx = []
    for c in minor:
        ci = np.where(tr.label.values == c)[0]
        if k == "random": idx += list(r.choice(ci, n, replace=False)); continue
        k = int(k); per = [n // k + (1 if i < n % k else 0) for i in range(k)]
        cs = pd.Series(clu[ci]).value_counts(); elig = cs[cs >= max(per)].index.values
        for cl, m in zip(r.choice(elig, k, replace=False), per):
            idx += list(r.choice(ci[clu[ci] == cl], m, replace=False))
    return np.array(idx)

# ---- encoder: cache outputs of the frozen lower layers
tk = AutoTokenizer.from_pretrained(P); enc = AutoModel.from_pretrained(P).eval()
def tokenize(texts):
    b = tk(["query: " + t for t in texts], padding="max_length", truncation=True, max_length=MAXLEN, return_tensors="pt")
    return b["input_ids"], b["attention_mask"]
def ext_mask(m): return (1.0 - m[:, None, None, :].float()) * torch.finfo(torch.float32).min
def run_layers(layers, h, m):
    e = ext_mask(m)
    for Lr in layers:
        o = Lr(h, attention_mask=e); h = o[0] if isinstance(o, tuple) else o
    return h
def pool(h, m): mm = m.unsqueeze(-1).float(); return (h * mm).sum(1) / mm.sum(1)
t0 = time.time()
cache = {}
for nm, df in (("train", tr), ("test", te)):
    ids, msk = tokenize(df.text.tolist()); H, F = [], []
    with torch.inference_mode():
        for i in range(0, len(ids), 128):
            h = enc.embeddings(input_ids=ids[i:i + 128]); h = run_layers(enc.encoder.layer[:N_FROZEN], h, msk[i:i + 128])
            H.append(h.half()); hf = run_layers(enc.encoder.layer[N_FROZEN:], h, msk[i:i + 128])
            F.append(torch.nn.functional.normalize(pool(hf, msk[i:i + 128]), dim=-1))
    cache[nm] = (torch.cat(H), msk, torch.cat(F).numpy())
print("cached lower layers", round(time.time() - t0), "s", flush=True)

def minority_f1(yp, minor):
    pc = f1_score(yte, yp, labels=list(range(len(labs))), average=None); return float(np.mean([pc[L[c]] for c in minor]))

def finetune(tri):
    top = copy.deepcopy(enc.encoder.layer[N_FROZEN:]); head = torch.nn.Linear(enc.config.hidden_size, len(labs))
    opt = torch.optim.AdamW([{"params": top.parameters(), "lr": 5e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=0.01)
    y = torch.tensor(ytr[tri]); cnt = np.bincount(ytr[tri], minlength=len(labs)).astype(float)
    w = torch.tensor(len(tri) / (len(labs) * np.maximum(cnt, 1)), dtype=torch.float32)
    Htr, Mtr, _ = cache["train"]; g = torch.Generator().manual_seed(0)
    steps = EPOCHS * int(np.ceil(len(tri) / BS)); sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, total_iters=steps)
    top.train()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(tri), generator=g)
        for i in range(0, len(tri), BS):
            bi = torch.tensor(tri)[perm[i:i + BS]]
            h = run_layers(top, Htr[bi].float(), Mtr[bi]); logits = head(pool(h, Mtr[bi]))
            loss = torch.nn.functional.cross_entropy(logits, y[perm[i:i + BS]], weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    top.eval(); Hte, Mte, _ = cache["test"]; P_ = []
    with torch.inference_mode():
        for i in range(0, len(Hte), 256): P_.append(head(pool(run_layers(top, Hte[i:i + 256].float(), Mte[i:i + 256]), Mte[i:i + 256])).argmax(1))
    return torch.cat(P_).numpy()

import os
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(int(r["draw"]), int(r["n"]), str(r["k"])) for r in rows}
for draw in range(DRAWS):
    minor = list(np.random.RandomState(1000 + draw).choice(feasible, n_minor, replace=False))
    maj = np.where(~tr.label.isin(minor).values)[0]
    for n, k in CONDS:
        if (draw, n, k) in done: continue
        tri = np.concatenate([maj, sample(minor, n, k, 10 * draw + 0)])
        t1 = time.time(); yp = finetune(tri); f_ft = minority_f1(yp, minor); mac = f1_score(yte, yp, average="macro")
        rr = RidgeClassifier(class_weight="balanced").fit(cache["train"][2][tri], ytr[tri]); f_fr = minority_f1(rr.predict(cache["test"][2]), minor)
        rows.append(dict(draw=draw, n=n, k=k, finetuned_f1=f_ft, finetuned_macro=mac, frozen_f1=f_fr, secs=round(time.time() - t1)))
        pd.DataFrame(rows).to_csv(out, index=False)
        print(draw, n, k, "ft", round(f_ft, 3), "frozen", round(f_fr, 3), round(time.time() - t1), "s", flush=True)
print("done", round(time.time() - t0), "s")
