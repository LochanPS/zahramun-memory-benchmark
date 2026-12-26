"""Added after seeing the results: can another model read the same safe log? python memory_threshold/extra_log.py MODEL_PATH OUT_DIR"""
import json, random, sys
import torch; torch.set_num_threads(2)
from engine import Engine
from world import *
F = facts(48, 111); r = random.Random("log"); qs = []     # the same logs as do_log in run.py
for f in F:
    G = [f] + r.sample([g for g in F if g["name"] != f["name"]], 11)
    E = [(d, note(g, g[k])) for g in G for k, d in (("stale", r.randint(1, 40)), ("true", r.randint(41, 90)))]
    qs.append("This is a log of notes. Later entries replace earlier ones.\n" + "\n".join(f"Day {d}: {x}" for d, x in sorted(E)) + f"\nWhat is the newest note about this: {KINDS[f['kind']].format(n=f['name'], v='...')} Reply with that note only, in one short sentence with the exact value.")
o = Engine(sys.argv[1], batch_tokens=4500).gen(qs); v = [read(f, x[0]) for f, x in zip(F, o)]; name = sys.argv[1].rstrip("/").split("/")[-1]
res = dict(model=name, right=sum(a == f["true"] for a, f in zip(v, F)), older_value=sum(a == f["stale"] for a, f in zip(v, F)), of=48)
json.dump(res, open(f"{sys.argv[2]}/extra_log_{name}.json", "w")); print(res)
