"""Count-vs-coverage protocol with TF-IDF vs frozen transformer embeddings (CPU).
Usage: python3 -I emb_run.py <dataset> <features: comma list of tfidf,xlmr,me5> <out_json>"""
import sys, os, json, time, numpy as np, pandas as pd
sys.path.insert(0, "./scripts")
from cc_lib import protocol, summarize
D = "./pubdata/"; M = "./models/"; C = "./emb_cache/"; os.makedirs(C, exist_ok=True)
name, feats, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]

def load(name):
    if name == "clinc150":
        d = json.load(open(D + "data_full.json"))
        tr = pd.DataFrame(d["train"], columns=["text", "label"]); te = pd.DataFrame(d["test"], columns=["text", "label"])
        tr["raw"], te["raw"] = tr.text, te.text; return tr, te, [7, 8, 9], 0
    if name == "banking77":
        tr = pd.read_csv(D + "train.csv").rename(columns={"category": "label"}); te = pd.read_csv(D + "test.csv").rename(columns={"category": "label"})
        tr["raw"], te["raw"] = tr.text, te.text; return tr, te, [7, 8, 9], 0
    if name == "massive_th":
        from pythainlp.tokenize import word_tokenize
        tok = lambda s: " ".join(t for t in word_tokenize(s, engine="newmm") if t.strip())
        def rd(f):
            x = pd.read_parquet(D + f"massive/th_{f}.parquet"); lab = x["intent"]
            if lab.dtype != object: lab = lab.astype(str)
            return pd.DataFrame(dict(raw=x["utt"], label=lab))
        tr, te = rd("train"), rd("test"); keep = tr.label.value_counts(); keep = keep[keep >= 40].index
        tr, te = tr[tr.label.isin(keep)].reset_index(drop=True), te[te.label.isin(keep)].reset_index(drop=True); tr["text"] = tr.raw.map(tok); te["text"] = te.raw.map(tok); return tr, te, [7, 8, 9], 150
    if name == "prachathai":
        df = pd.read_csv(D + "prachathai_single.csv").dropna()
        tr = pd.concat([g.sample(min(len(g), 1000), random_state=0) for _, g in df[df.split != "test"].groupby("label")])
        te = df[df.split == "test"]; return tr.reset_index(drop=True), te.reset_index(drop=True), [1, 2, 3, 4, 5, 6], 0

def embed(model, texts, key):
    f = C + key + ".npy"
    if os.path.exists(f): return np.load(f)
    import torch; from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(2)
    path = M + ("xlm-roberta-base" if model == "xlmr" else "multilingual-e5-base")
    tk = AutoTokenizer.from_pretrained(path); md = AutoModel.from_pretrained(path).eval()
    pre = "query: " if model == "me5" else ""; outv = []; t0 = time.time()
    order = np.argsort([len(t) for t in texts]); texts = [texts[i] for i in order]
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            b = tk([pre + t for t in texts[i:i + 64]], padding=True, truncation=True, max_length=128, return_tensors="pt")
            h = md(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1); outv.append(torch.nn.functional.normalize(e, dim=-1).numpy())
            if i % 2560 == 0: print(key, i, len(texts), round(time.time() - t0), "s", flush=True)
    E = np.vstack(outv); R = np.empty_like(E); R[order] = E; np.save(f, R); return R

tr, te, mseeds, mpm = load(name); res = {}
for ft in feats:
    Xtr = Xte = None
    if ft != "tfidf":
        Xtr = embed(ft, tr.raw.tolist(), f"{name}_{ft}_train"); Xte = embed(ft, te.raw.tolist(), f"{name}_{ft}_test")
    allr = []
    for ms in mseeds:
        r, _ = protocol(tr, te, minor_seed=ms, cws=(None, "balanced"), Xtr=Xtr, Xte=Xte, minor_pool_min=mpm); r["minor_seed"] = ms; allr.append(r)
    r = pd.concat(allr); r.to_csv(out.replace(".json", f"_{ft}_raw.csv"), index=False)
    res[ft] = {cw: {k: float(v) for k, v in d.items()} for cw, d in summarize(r).items()}
    print(name, ft, json.dumps({k: round(v, 3) for k, v in res[ft]["none"].items()}), flush=True)
json.dump(dict(dataset=name, n_train=len(tr), n_test=len(te), n_classes=int(tr.label.nunique()), results=res), open(out, "w"), indent=1)
