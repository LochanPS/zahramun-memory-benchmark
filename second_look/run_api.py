"""python second_look/run_api.py <model> <calls per minute> <sites>. Same sites, looks and prompts as run.py, for a hosted model."""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
from looks import *; from world import parse; from api import Api
name, rpm, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); T = 5
out = f"results/second_look/{name}_0of1.jsonl"
done = {json.loads(l)["block"] for l in open(out)} if os.path.exists(out) else set()
X = load("test", 4, seed=2); A = Api(name, rpm, os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_{os.path.basename(out)}"))
FORM = "Give your answer and the probability (0-100) that it is correct. End with exactly this form:\nAnswer: <letter>\nProbability: <number>"
def ask(text, ims, o):
    for _ in range(2):
        r = A(text.replace("Answer with the letter only.", FORM), ims[0] if len(ims) == 1 else ims, 3000).split("</thought>")[-1]; a, c = parse(r, o)
        if a: break
    if not a: return [.25] * 4, r[-200:]
    c = min(max(.25 if c is None else c, .01), .99); return [c if v == a else (1 - c) / 3 for v in o], r[-60:]
def site(b, i, x, q):
    im = [look(x["image"], q[t], 100000 * b + 100 * i + t) for t in range(T)]; o = x["options"]; r = dict(block=b, id=x["id"], truth=x["truth"], options=o, quality=q)
    z = [ask(prompt("none", o), [im[t]], o) for t in range(T)]; r["blind"] = [v[0] for v in z]; r["raw"] = {"blind": [v[1] for v in z]}
    for w in ("plain", "warned"):
        r[w] = [r["blind"][0]]; r["raw"][w] = []
        for t in range(1, T): p, s = ask(prompt(w, o, a=o[int(np.argmax(r[w][-1]))]), [im[t]], o); r[w].append(p); r["raw"][w].append(s)
    r["all"], s = ask(prompt("all", o, n=T), im, o); r["raw"]["all"] = s; return r
for b in range(N // 8):
    if b in done: continue
    xs = X[8 * b:8 * b + 8]; g = np.random.default_rng(b); q = [["poor"] + [str(v) for v in g.choice(["poor", "fair", "good"], T - 1)] for _ in xs]
    with cf.ThreadPoolExecutor(8) as p: R = list(p.map(site, [b] * 8, range(8), xs, q))
    with open(out, "a") as f: f.write("".join(json.dumps(r) + "\n" for r in R))
    print(b, A.count, flush=True)
