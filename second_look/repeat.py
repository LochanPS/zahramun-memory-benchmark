"""Repeat of the labelled-note result on fresh places (PLAN8.md). python second_look/repeat.py <model> <sites> <calls per minute>. Resumes."""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
import looks; from places import *; from world import parse
from api import Api
name, N, T = sys.argv[1], int(sys.argv[2]), 5
TAG = {"plain": "", "words": dict(poor=" That note was made from a very unclear view.", good=" That note was made from a clear view."), "neutral": " That note was made on an earlier visit."}
for k in ("words", "neutral"): looks.HEAD[k] = looks.HEAD["plain"].replace("\n", "{v}\n")
FORM = "Give your answer and the probability (0-100) that it is correct. End with exactly this form:\nAnswer: <letter>\nProbability: <number>"
A = Api(name, float(sys.argv[3]), os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_repeat_{name}.jsonl"))
out = f"results/second_look/repeat/{name}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
X = load("fresh")[:N]; assert len(X) == N
def ask(t, im, o):
    """A reply without a readable answer is asked again up to twice; the added blank lines only avoid getting the stored reply back."""
    for k in range(3):
        v, c = parse(A.final(t.replace("Answer with the letter only.", FORM) + "\n" * k, im), o)
        if v: break
    c = min(max(.25 if c is None else c, .25), .99)
    return dict(a=v, p=[.25] * 4 if v is None else [c if u == v else (1 - c) / 3 for u in o], tries=k + 1)
def run(j):
    x = X[j]; o = x["options"]; later = [str(v) for v in np.random.default_rng([1000, j]).choice(["poor", "good"], T - 1)]; q1 = prompt("none", o)
    im = [look(x["image"], q, 15000000 + 100 * j + t) for t, q in enumerate(["poor"] + later)]; first, *blind = [ask(q1, i, o) for i in im]; own = {}
    for kind in TAG:
        note, view, P = first["a"], "poor", []
        for t in range(T - 1):
            tag = TAG[kind][view] if kind == "words" else TAG[kind]
            r = ask(prompt(kind, o, a=note, v=tag) if note else q1, im[t + 1], o); P.append(dict(r, view=view))
            view = "good" if r["a"] == note and "good" in (view, later[t]) else later[t]; note = r["a"]
        own[kind] = P
    return dict(id=x["id"], truth=x["truth"], options=o, later=later, first=first, blind=blind, own=own)
with cf.ThreadPoolExecutor(8) as p:
    for f in cf.as_completed([p.submit(run, j) for j in range(N) if X[j]["id"] not in done]):
        r = f.result(); print(r["id"], A.count, flush=True)
        with open(out, "a") as h: h.write(json.dumps(r) + "\n")
