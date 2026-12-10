import numpy as np, pandas as pd, torch, time
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(2)
P = "./models/wangchanberta"; D = "./pubdata/massive/"
tk = AutoTokenizer.from_pretrained(P); md = AutoModel.from_pretrained(P).eval()
def rd(f):
    x = pd.read_parquet(D + f"th_{f}.parquet"); return pd.DataFrame(dict(raw=x["utt"], label=x["intent"].astype(str)))
tr, te = rd("train"), rd("test"); vc = tr.label.value_counts(); keep = vc[vc >= 40].index
for nm, df in [("train", tr[tr.label.isin(keep)]), ("test", te[te.label.isin(keep)])]:
    texts = [s.lower().replace(" ", "<_>") for s in df.raw.tolist()]   # WangchanBERTa preprocessing: lowercase, space token
    order = np.argsort([len(t) for t in texts]); outv = []; t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            b = tk([texts[j] for j in order[i:i + 64]], padding=True, truncation=True, max_length=128, return_tensors="pt")
            h = md(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
            outv.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).numpy())
    E = np.vstack(outv); R = np.empty_like(E); R[order] = E
    np.save(f"./emb_cache/massive_th_wcb_{nm}.npy", R); print(nm, R.shape, round(time.time() - t0), "s", flush=True)
