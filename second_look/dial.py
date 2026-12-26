"""Stage 5 (PLAN5.md). python second_look/dial.py <model path> [sites]  or  dial.py api:<model> <sites> <calls per minute>. Resumes."""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
from looks import *; from world import parse
name = sys.argv[1]; api = name.startswith("api:"); name = name.removeprefix("api:"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 160; QS = ("poor", "good"); PS = (25, 60, 95)
out = f"results/second_look/dial/{name.split('/')[-1]}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
used = {x["id"] for n, s in ((4, 2), (8, 3), (16, 4)) for x in load("test", n, seed=s)}
X = [x for x in load("test", 24, seed=5) if x["id"] not in used]; X = [X[i] for i in np.random.default_rng(5).permutation(len(X))][:N]; assert len(X) == N
HEAD["dial"] = HEAD["plain"].replace("\n", " Notes like this one are right {p}% of the time.\n")
FORM = "Give your answer and the probability (0-100) that it is correct. End with exactly this form:\nAnswer: <letter>\nProbability: <number>"
def cases(j):
    x = X[j]; wrong = str(np.random.default_rng([700, j]).choice([v for v in x["options"] if v != x["truth"]])); im = {q: look(x["image"], q, 11000000 + 100 * j) for q in QS}; o = x["options"]
    c = [(f"none {q}", prompt("none", o), im[q]) for q in QS] + [(f"{k} {p} {q}", prompt("dial", o, a=a, p=p), im[q]) for q in QS for p in PS for k, a in (("right", x["truth"]), ("wrong", wrong))]
    return dict(id=x["id"], truth=x["truth"], options=o, wrong=wrong), c
def save(r):
    with open(out, "a") as f: f.write(json.dumps(r) + "\n")
    print(r["id"], flush=True)
todo = [j for j in range(N) if X[j]["id"] not in done]
if api:
    from api import Api
    A = Api(name, float(sys.argv[3]), os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_dial_{name}.jsonl"))
    def ask(t, im, o):
        r = A.final(t.replace("Answer with the letter only.", FORM), im); a, c = parse(r, o); c = min(max(.25 if c is None else c, .25), .99)
        return [.25] * 4 if a is None else [c if v == a else (1 - c) / 3 for v in o], a, r[-60:]
    def site(j):
        r, c = cases(j); z = {k: ask(t, im, r["options"]) for k, t, im in c}
        return dict(r, probs={k: v[0] for k, v in z.items()}, answer={k: v[1] for k, v in z.items()}, raw={k: v[2] for k, v in z.items()})
    with cf.ThreadPoolExecutor(8) as p:
        for r in p.map(site, todo): save(r)
else:
    import torch; from vlm import VLM
    torch.set_num_threads(4); M = VLM(name)
    for b in range(0, len(todo), 16):
        S = [cases(j) for j in todo[b:b + 16]]; P = [M([c[i][1] for _, c in S], [[c[i][2]] for _, c in S]) for i in range(len(S[0][1]))]
        for s, (r, c) in enumerate(S):
            pr = {c[i][0]: P[i][s] for i in range(len(c))}
            save(dict(r, probs=pr, answer={k: r["options"][int(np.argmax(v))] for k, v in pr.items()}))
