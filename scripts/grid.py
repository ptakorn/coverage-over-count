"""Pre-specified synthetic grid. Usage: python3 -I grid.py <shard> <nshards> <out_csv>"""
import sys, json, itertools, time; sys.path.insert(0, "./scripts")
from cc_lib import generate, dispersion, protocol, summarize
GRID = dict(M=[1, 2, 4, 8, 16], p_mode=[0.1, 0.3, 0.5], p_core=[0.05, 0.15], overlap=[0.0, 0.5], skew=[1.0])
cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
shard, ns, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rows = []
for i, c in enumerate(cfgs):
    if i % ns != shard: continue
    t = time.time(); tr, te = generate(seed=100 + i, **c)
    res, minor = protocol(tr, te); ev, ra = dispersion(tr, minor)
    s = summarize(res)["none"]; rows.append(dict(cfg=i, **c, ev8=ev, ratio=ra, **s))
    import pandas as pd; pd.DataFrame(rows).to_csv(out, index=False)
    print(i, c, round(time.time() - t), "s", flush=True)
