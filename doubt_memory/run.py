"""python doubt_memory/run.py local <shard> <shards> | python doubt_memory/run.py <gemini model>. Resumes from the output file."""
import json, os, re, sys, concurrent.futures as cf
import torch
sys.path.insert(0, "doubt_memory")
from world import *
name = sys.argv[1]; local = name == "local"; sh, ns = (int(sys.argv[2]), int(sys.argv[3])) if local else (0, 1)
out = f"results/doubt_memory/{name}{sh if local else ''}.jsonl"
done = {(r["block"], r["cond"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
items = load("test", 3, seed=1); K = {"clean": 0, "lowres": 16, "noise": 80}
if local:
    torch.set_num_threads(4 // ns); from local import Local; M = Local()
    def ask(t, o, im=None):
        p = M.run(t, im, 0, "Answer: "); i = int(np.argmax(p)); return dict(raw=p, ans=o[i], conf=p[i])
    write = lambda t, im=None, n=50: M.run(t, im, n)
else:
    from api import Api; M = Api(name, 14)
    def ask(t, o, im=None): r = M(t, im); a, c = parse(r, o); return dict(raw=r, ans=a, conf=c)
    write = lambda t, im=None, n=300: M(t, im, n)

def one(x, kind, k):
    o = opts(x["options"]); im = damage(x["image"], kind, K[kind], k); r = dict(id=x["id"], truth=x["truth"], options=x["options"], kind=kind)
    r["direct"] = ask(DIRECT.format(o=o), x["options"], im); r["note"] = {w: write(t.format(o=o), im) for w, t in WRITE.items()}
    c = r["direct"]["conf"]; r["note"]["score"] = r["note"]["task"] + (f" (Recorded when seen: {round(100 * c)}% sure.)" if c is not None else "")
    for w, m in r["note"].items(): r[w] = ask(READ.format(m=m, o=o), x["options"])
    return r

def eight(xs, kinds, start):
    """one() for a whole block at once, for the local model."""
    O = [opts(x["options"]) for x in xs]; ims = [damage(x["image"], k, K[k], start + i) for i, (x, k) in enumerate(zip(xs, kinds))]
    R = [dict(id=x["id"], truth=x["truth"], options=x["options"], kind=k, note={}) for x, k in zip(xs, kinds)]
    def put(w, texts, im):
        for r, p in zip(R, M.many(texts, im, 0, "Answer: ")): i = int(np.argmax(p)); r[w] = dict(raw=p, ans=r["options"][i], conf=p[i])
    put("direct", [DIRECT.format(o=o) for o in O], ims)
    for w, t in WRITE.items():
        for r, n in zip(R, M.many([t.format(o=o) for o in O], ims, 80)): r["note"][w] = n
    for r in R: r["note"]["score"] = r["note"]["task"] + f" (Recorded when seen: {round(100 * r['direct']['conf'])}% sure.)"
    for w in ("free", "task", "doubt", "score"): put(w, [READ.format(m=r["note"][w], o=o) for r, o in zip(R, O)], [None] * 8)
    return R

def block(b, cond):
    xs = items[8 * b:8 * b + 8]; kinds = [cond] * 8 if cond != "mixed" else ["lowres", "noise"] * 4
    if local: R = eight(xs, kinds, 8 * b)
    else:
        with cf.ThreadPoolExecutor(6) as p: R = list(p.map(one, xs, kinds, range(8 * b, 8 * b + 8)))
    for w in ("doubt", "score"):
        t = write(MERGE.format(m="\n".join(f"Site {i + 1}: {r['note'][w]}" for i, r in enumerate(R))), None, 200)
        for i, r in enumerate(R):
            g = re.search(rf"^\W*(?:Site\W*)?{i + 1}\b[^\n]*", t, re.M | re.I); r["note"][w + "_merged"] = g[0].strip() if g else "(no entry for this site)"
    for r in R:
        for w in ("doubt_merged", "score_merged"): r[w] = ask(READ.format(m=r["note"][w], o=opts(r["options"])), r["options"])
    with open(out, "a") as f: f.write("".join(json.dumps(dict(r, block=b, cond=cond)) + "\n" for r in R))
    print(name, b, cond, flush=True)

for b in range(sh, 15, ns):
    for cond in (("clean", "lowres", "noise") if local else ("mixed",)):
        if (b, cond) not in done: block(b, cond)
