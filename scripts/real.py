"""Run the count-vs-coverage protocol and dispersion indices on real datasets (+ the template email set).
Usage: python3 -I real.py <dataset> <out_json>"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "./scripts")
from cc_lib import protocol, summarize, dispersion
D = "./pubdata/"; name, out = sys.argv[1], sys.argv[2]
rs = np.random.RandomState(0)
def split(df, frac=0.2):
    idx = rs.permutation(df.index); k = int(len(df) * frac)
    return df.loc[idx[k:]].reset_index(drop=True), df.loc[idx[:k]].reset_index(drop=True)
if name == "clinc150":
    d = json.load(open(D + "data_full.json"))
    tr = pd.DataFrame(d["train"], columns=["text", "label"]); te = pd.DataFrame(d["test"], columns=["text", "label"]); mseeds = [7, 8, 9]
elif name == "banking77":
    tr = pd.read_csv(D + "train.csv").rename(columns={"category": "label"}); te = pd.read_csv(D + "test.csv").rename(columns={"category": "label"}); mseeds = [7, 8, 9]
elif name == "wisesight":
    import os
    cache = D + "wisesight_tok.csv"
    if os.path.exists(cache): df = pd.read_csv(cache).dropna()
    else:
      from pythainlp.tokenize import word_tokenize
      txt = open(D + "train.txt", encoding="utf-8").read().split("\n")[:24063]
      lab = open(D + "train_label.txt", encoding="utf-8").read().split("\n")[:24063]
      df = pd.DataFrame(dict(text=[" ".join(t for t in word_tokenize(s, engine="newmm") if t.strip()) for s in txt], label=lab))
      df = df[df.text.str.len() > 0]; df.to_csv(cache, index=False)
    tr, te = split(df); mseeds = [1, 2, 3, 4, 5, 6]
elif name == "email_template":
    df = pd.read_csv("./data/emails_v2.csv").drop_duplicates("body")
    df = df[df.language == "English"].rename(columns={"body": "text", "workflow_category": "label"})[["text", "label"]]
    tr, te = split(df); mseeds = [1, 2, 3, 4, 5, 6]
if len(sys.argv) > 3 and sys.argv[3] == "index":
    from cc_lib import ev8_excess
    labs = sorted(tr.label.unique()); minors = set()
    for ms in mseeds: minors |= set(np.random.RandomState(ms).choice(labs, len(labs) // 3, replace=False))
    ex, er, en = ev8_excess(tr, sorted(minors)); j = json.load(open(out)); j.update(ev8_excess=ex, ev8_null=en)
    json.dump(j, open(out, "w"), indent=1); print(name, "ev8", round(er, 3), "null", round(en, 3), "excess", round(ex, 3)); sys.exit()
res_all, minors = [], []
for ms in mseeds:
    res, minor = protocol(tr, te, minor_seed=ms); res["minor_seed"] = ms; res_all.append(res); minors += minor
res = pd.concat(res_all)
minors = sorted(set(minors)); ev, ra = dispersion(tr, minors)
s = summarize(res)["none"]
json.dump(dict(dataset=name, n_train=len(tr), n_test=len(te), n_classes=int(tr.label.nunique()), minority_classes_used=len(minors),
               ev8=ev, ratio=ra, **{k: float(v) for k, v in s.items()}), open(out, "w"), indent=1)
res.to_csv(out.replace(".json", "_raw.csv"), index=False)
print(name, json.dumps(dict(ev8=ev, ratio=ra, **{k: round(float(v), 3) for k, v in s.items()})))
