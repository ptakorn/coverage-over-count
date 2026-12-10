"""Pre-specified grid, block 2: identical parameters with short documents (mean_len=6). Also records ev8_excess.
Usage: python3 -I grid2.py <shard> <nshards> <out_csv>"""
import sys, itertools, time; sys.path.insert(0, "./scripts")
import pandas as pd
from cc_lib import generate, dispersion, protocol, summarize, ev8_excess
GRID = dict(M=[1, 2, 4, 8, 16], p_mode=[0.1, 0.3, 0.5], p_core=[0.05, 0.15], overlap=[0.0, 0.5], skew=[1.0])
cfgs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
shard, ns, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rows = []
for i, c in enumerate(cfgs):
    if i % ns != shard: continue
    t = time.time(); tr, te = generate(seed=200 + i, mean_len=6, **c)
    res, minor = protocol(tr, te); ev, ra = dispersion(tr, minor); ex, _, en = ev8_excess(tr, minor)
    rows.append(dict(cfg=i, mean_len=6, **c, ev8=ev, ev8_null=en, ev8_excess=ex, ratio=ra, **summarize(res)["none"]))
    pd.DataFrame(rows).to_csv(out, index=False); print(i, round(time.time() - t), "s", flush=True)
