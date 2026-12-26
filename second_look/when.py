"""Stage 4 (PLAN4.md): python second_look/when.py <model path> [split] [sites]. Resumes from its output file."""
import json, os, sys, torch
sys.path.insert(0, "second_look")
from looks import *; from vlm import VLM
path = sys.argv[1]; split = sys.argv[2] if len(sys.argv) > 2 else "test"; N = int(sys.argv[3]) if len(sys.argv) > 3 else 160; T = 5; QS = ("poor", "fair", "good")
out = f"results/second_look/{'when' if split == 'test' else 'dev'}/{'when_' if split != 'test' else ''}{path.split('/')[-1]}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["block"] for l in open(out)} if os.path.exists(out) else set()
used = {x["id"] for x in load("test", 4, seed=2)} | {x["id"] for x in load("test", 8, seed=3)} if split == "test" else set()  # covers every site stage 3 could draw
X = [x for x in load(split, 16, seed=4) if x["id"] not in used]; X = [X[i] for i in np.random.default_rng(4).permutation(len(X))][:N]; assert len(X) == N
torch.set_num_threads(4); M = VLM(path)
HEAD["other"] = HEAD["plain"].replace("a site you have visited before. Your memory of the site:", "a site you have never visited before. Your memory of a different site:")
B = 16
for b in range(N // B):
    if b in done: continue
    xs = X[B * b:B * b + B]; ix = [B * b + i for i in range(B)]; g = [np.random.default_rng([600, j]) for j in ix]
    later = [[str(v) for v in k.choice(QS, T - 1)] for k in g]; wrong = [str(k.choice([o for o in x["options"] if o != x["truth"]])) for k, x in zip(g, xs)]
    first = {q: [[look(x["image"], q, 9000000 + 100 * j)] for x, j in zip(xs, ix)] for q in QS}  # same crop and turn, only the damage differs
    im = [[[look(x["image"], later[i][t - 1], 9000000 + 100 * ix[i] + t)] for i, x in enumerate(xs)] for t in range(1, T)]
    ask = lambda w, pics, notes=None: M([prompt(w, x["options"], **(dict(a=notes[i]) if notes else {})) for i, x in enumerate(xs)], pics)
    top = lambda P: [x["options"][int(np.argmax(p))] for x, p in zip(xs, P)]
    none = {q: ask("none", first[q]) for q in QS}; blind = [ask("none", p) for p in im]; plain = {}
    for q in QS:
        P = [none[q]]
        for p in im: P.append(ask("plain", p, top(P[-1])))
        plain[q] = P[1:]
    note = {f"{w} {k} {q}": ask(v, first[q], n) for w, v in (("same", "plain"), ("other", "other"), ("warned", "warned")) for k, n in (("right", [x["truth"] for x in xs]), ("wrong", wrong)) for q in QS}
    with open(out, "a") as f:
        for i, x in enumerate(xs): f.write(json.dumps(dict(block=b, id=x["id"], truth=x["truth"], options=x["options"], wrong=wrong[i], later=later[i], none={q: none[q][i] for q in QS}, blind=[p[i] for p in blind], plain={q: [p[i] for p in plain[q]] for q in QS}, note={k: p[i] for k, p in note.items()})) + "\n")
    print(b, flush=True)
