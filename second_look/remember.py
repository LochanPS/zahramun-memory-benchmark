"""Own notes that carry how good the view was (PLAN7.md). python second_look/remember.py <model path> [sites]  or  remember.py api:<model> <sites> <calls per minute>. Resumes."""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
import looks; from places import *; from world import parse
name = sys.argv[1]; api = name.startswith("api:"); name = name.removeprefix("api:"); N = int(sys.argv[2]) if len(sys.argv) > 2 else 160; T = 5; QS = ("poor", "good")
RATE = {"Qwen3-VL-2B-Instruct": (40, 70), "InternVL3-2B-hf": (30, 70), "gemma-4-26b-a4b-it": (40, 75)}[name.split("/")[-1]]  # accuracy on satellite pictures, nearest 5
RATE = dict(zip(QS, RATE)); VIEW = dict(poor="That note was made from a very unclear view.", good="That note was made from a clear view.")
out = f"results/second_look/remember/{name.split('/')[-1]}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
X = load("next")[:N]; assert len(X) == N; todo = [j for j in range(N) if X[j]["id"] not in done]
looks.HEAD["number"] = looks.HEAD["plain"].replace("\n", " Notes like this one are right {p}% of the time.\n"); looks.HEAD["words"] = looks.HEAD["plain"].replace("\n", " {v}\n")
def start(j):
    x = X[j]; later = [str(v) for v in np.random.default_rng([900, j]).choice(QS, T - 1)]
    return dict(id=x["id"], truth=x["truth"], options=x["options"], later=later), {q: look(x["image"], q, 14000000 + 100 * j) for q in QS}, [look(x["image"], q, 14000000 + 100 * j + t + 1) for t, q in enumerate(later)]
def run(S, ask):
    """S: sites. ask(prompts, pictures, options) -> probabilities, answers."""
    R, F, I = zip(*[start(j) for j in S]); O = [r["options"] for r in R]; q1 = [prompt("none", o) for o in O]
    none = {q: ask(q1, [f[q] for f in F], O) for q in QS}; blind = [ask(q1, [i[t] for i in I], O) for t in range(T - 1)]; own = {}
    for kind in ("plain", "number", "words"):
        for q in QS:
            note = list(none[q][1]); view = [q] * len(R); P = []
            for t in range(T - 1):
                p, a = ask([prompt(kind, o, a=n, p=RATE[v], v=VIEW[v]) if n else p0 for o, n, v, p0 in zip(O, note, view, q1)], [i[t] for i in I], O)
                P.append((p, a, list(view)))  # view: what the note that was read said about itself
                for i, r in enumerate(R):  # a repeated answer keeps its best view; a new answer takes the new view
                    now = r["later"][t]; view[i] = "good" if a[i] == note[i] and "good" in (view[i], now) else now
                note = list(a)
            own[f"{kind} {q}"] = P
    for i, r in enumerate(R):
        g = lambda z: dict(p=z[0][i], a=z[1][i], **({"view": z[2][i]} if len(z) > 2 else {}))
        with open(out, "a") as f: f.write(json.dumps(dict(r, none={q: g(none[q]) for q in QS}, blind=[g(b) for b in blind], own={k: [g(b) for b in v] for k, v in own.items()})) + "\n")
        print(r["id"], flush=True)
if api:
    from api import Api
    A = Api(name, float(sys.argv[3]), os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_remember_{name}.jsonl"))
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
