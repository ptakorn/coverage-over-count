"""Pre-specified phrase-level grid. Usage: python3 -I grid3.py <shard> <nshards> <out_csv>"""
import sys, itertools, time; sys.path.insert(0, "./scripts")
import pandas as pd
from cc_lib import generate_phrase, dispersion, protocol, summarize, ev8_excess
GRID = dict(M=[1, 2, 4, 8, 16], share=[0.0, 0.5], overlap=[0.0, 0.5], noise=[0.3, 1.0])
cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
shard, ns, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rows = []
for i, c in enumerate(cfgs):
    if i % ns != shard: continue
    t = time.time(); tr, te = generate_phrase(seed=300 + i, **c)
    res, minor = protocol(tr, te); ev, ra = dispersion(tr, minor); ex, _, en = ev8_excess(tr, minor)
    rows.append(dict(cfg=i, **c, ev8=ev, ev8_null=en, ev8_excess=ex, ratio=ra, **summarize(res)["none"]))
    pd.DataFrame(rows).to_csv(out, index=False); print(i, c, round(time.time() - t), "s", flush=True)
