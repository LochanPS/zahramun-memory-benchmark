"""python second_look/run.py <model path> <shard> <shards>. Resumes from its output file."""
import json, os, sys, torch
sys.path.insert(0, "second_look")
from looks import *; from vlm import VLM
path, sh, ns = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); torch.set_num_threads(max(1, 4 // ns)); T = 5
out = f"results/second_look/{path.split('/')[-1]}_{sh}of{ns}.jsonl"
done = {json.loads(l)["block"] for l in open(out)} if os.path.exists(out) else set()
X = load("test", 4, seed=2); M = VLM(path)
for b in range(sh, len(X) // 8, ns):
    if b in done: continue
    xs = X[8 * b:8 * b + 8]; g = np.random.default_rng(b); O = [x["options"] for x in xs]
    q = [["poor"] + [str(v) for v in g.choice(["poor", "fair", "good"], T - 1)] for _ in xs]
    im = [[look(x["image"], q[i][t], 100000 * b + 100 * i + t) for t in range(T)] for i, x in enumerate(xs)]
    blind = [M([prompt("none", o) for o in O], [[im[i][t]] for i in range(8)]) for t in range(T)]
    R = [dict(block=b, id=x["id"], truth=x["truth"], options=x["options"], quality=q[i], blind=[blind[t][i] for t in range(T)]) for i, x in enumerate(xs)]
    for w in ("plain", "score", "warned"):
        for r in R: r[w] = [r["blind"][0]]
        for t in range(1, T):
            tx = []
            for r in R: p = r[w][-1]; k = int(np.argmax(p)); tx.append(prompt(w, r["options"], a=r["options"][k], c=round(100 * p[k])))
            for r, p in zip(R, M(tx, [[im[i][t]] for i in range(8)])): r[w].append(p)
    P = []
    for a in (0, 4): P += M([prompt("all", o, n=T) for o in O[a:a + 4]], im[a:a + 4])
    for r, p in zip(R, P): r["all"] = p
    with open(out, "a") as f: f.write("".join(json.dumps(r) + "\n" for r in R))
    print(b, flush=True)
