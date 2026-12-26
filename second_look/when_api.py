"""Stage 4 addition (PLAN4.md), Test B on a hosted model. python second_look/when_api.py <model> <calls per minute> <sites>. Resumes."""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
from looks import *; from world import parse; from api import Api
name, rpm, N = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); QS = ("poor", "good")
out = f"results/second_look/when_b/{name}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
used = {x["id"] for x in load("test", 4, seed=2)} | {x["id"] for x in load("test", 8, seed=3)}
X = [x for x in load("test", 16, seed=4) if x["id"] not in used]; X = [X[i] for i in np.random.default_rng(4).permutation(len(X))][:N]  # same order as when.py
A = Api(name, rpm, os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_when_{name}.jsonl"))
FORM = "Give your answer and the probability (0-100) that it is correct. End with exactly this form:\nAnswer: <letter>\nProbability: <number>"
def ask(w, pic, o, **k): r = A.final(prompt(w, o, **k).replace("Answer with the letter only.", FORM), pic); return parse(r, o)[0], r[-60:]
def site(j):
    x = X[j]; o = x["options"]; g = np.random.default_rng([600, j]); g.choice(("poor", "fair", "good"), 4); wrong = str(g.choice([v for v in o if v != x["truth"]]))  # same draws as when.py
    r = dict(id=x["id"], truth=x["truth"], options=o, wrong=wrong, answer={}, raw={})
    for q in QS:
        im = look(x["image"], q, 9000000 + 100 * j)
        for key, w, k in [(f"none {q}", "none", {})] + [(f"{l} {t} {q}", w, dict(a=a)) for l, w in (("same", "plain"), ("warned", "warned")) for t, a in (("right", x["truth"]), ("wrong", wrong))]: r["answer"][key], r["raw"][key] = ask(w, im, o, **k)
    return r
with cf.ThreadPoolExecutor(8) as p:
    for r in p.map(site, [j for j in range(N) if X[j]["id"] not in done]):
        with open(out, "a") as f: f.write(json.dumps(r) + "\n")
        print(r["id"], A.count, flush=True)
