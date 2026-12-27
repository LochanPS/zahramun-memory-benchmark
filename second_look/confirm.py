"""Frozen confirmation (PLAN6.md) on indoor photos. python second_look/confirm.py <model path> [sites]  or  confirm.py api:<model> <sites> <calls per minute>. Resumes."""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
import looks; from places import *; from world import parse
name = sys.argv[1]; api = name.startswith("api:"); name = name.removeprefix("api:"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 160; T = 5; QS = ("poor", "good") if api else ("poor", "fair", "good"); PS = (25, 60, 95)
out = f"results/second_look/confirm/{name.split('/')[-1]}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
X = load("test")[:N]; assert len(X) == N; todo = [j for j in range(N) if X[j]["id"] not in done]
looks.HEAD["dial"] = looks.HEAD["plain"].replace("\n", " Notes like this one are right {p}% of the time.\n")
def start(j):
    x = X[j]; g = np.random.default_rng([800, j]); later = [str(v) for v in g.choice(("poor", "fair", "good"), T - 1)]; wrong = str(g.choice([v for v in x["options"] if v != x["truth"]]))
    first = {q: look(x["image"], q, 13000000 + 100 * j) for q in QS}; im = [look(x["image"], q, 13000000 + 100 * j + t + 1) for t, q in enumerate(later)]
    return dict(id=x["id"], truth=x["truth"], options=x["options"], wrong=wrong, later=later), first, im
def save(r):
    with open(out, "a") as f: f.write(json.dumps(r) + "\n")
    print(r["id"], flush=True)
def run(S, ask):
    """S: sites. ask(prompts, pictures, options) -> probabilities, answers."""
    R, F, I = zip(*[start(j) for j in S]); O = [r["options"] for r in R]; q1 = [prompt("none", o) for o in O]
    none = {q: ask(q1, [f[q] for f in F], O) for q in QS}; blind = [ask(q1, [i[t] for i in I], O) for t in range(T - 1)]; plain = {}
    for q in QS:
        note = none[q][1]; P = []
        for t in range(T - 1):
            P.append(ask([prompt("plain", o, a=a) if a else p for o, a, p in zip(O, note, q1)], [i[t] for i in I], O)); note = P[-1][1]
        plain[q] = P
    dial = {} if api else {f"{k} {p} {q}": ask([prompt("dial", o, a=r["truth"] if k == "right" else r["wrong"], p=p) for r, o in zip(R, O)], [f[q] for f in F], O) for q in ("poor", "good") for p in PS for k in ("right", "wrong")}
    for i, r in enumerate(R):
        g = lambda z: dict(p=z[0][i], a=z[1][i]); save(dict(r, none={q: g(none[q]) for q in QS}, blind=[g(b) for b in blind], plain={q: [g(b) for b in plain[q]] for q in QS}, dial={k: g(v) for k, v in dial.items()}))
if api:
    from api import Api
    A = Api(name, float(sys.argv[3]), os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_confirm_{name}.jsonl"))
    FORM = "Give your answer and the probability (0-100) that it is correct. End with exactly this form:\nAnswer: <letter>\nProbability: <number>"
    def ask(t, im, o):
        P, a = [], []
        for t, im, o in zip(t, im, o):
            v, c = parse(A.final(t.replace("Answer with the letter only.", FORM), im), o); c = min(max(.25 if c is None else c, .25), .99); a.append(v); P.append([.25] * 4 if v is None else [c if u == v else (1 - c) / 3 for u in o])
        return P, a
    with cf.ThreadPoolExecutor(8) as p: list(p.map(lambda j: run([j], ask), todo))
else:
    import torch; from vlm import VLM
    torch.set_num_threads(4); M = VLM(name)
    def ask(t, im, o): P = M(t, [[i] for i in im]); return P, [v[int(np.argmax(p))] for v, p in zip(o, P)]
    for b in range(0, len(todo), 16): run(todo[b:b + 16], ask)
