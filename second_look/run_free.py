"""Stage 3 (PLAN3.md): free-text notes, question asked only at the end. Resumes from its output file.
python second_look/run_free.py local <model path> <shard> <shards> [split] [sites]
python second_look/run_free.py api <model> <calls per minute> <sites>"""
import json, os, sys, concurrent.futures as cf
sys.path.insert(0, "second_look"); sys.path.insert(0, "doubt_memory")
from looks import *; from world import parse
mode, name = sys.argv[1:3]; T = 5; base = name.split("/")[-1]
sh, ns = (int(sys.argv[3]), int(sys.argv[4])) if mode == "local" else (0, 1)
split = sys.argv[5] if mode == "local" and len(sys.argv) > 5 else "test"
N = int(sys.argv[6]) if mode == "local" and len(sys.argv) > 6 else int(sys.argv[4]) if mode == "api" else 160
out = f"results/second_look/{'free' if split == 'test' else 'dev'}/{base}_{sh}of{ns}.jsonl"; os.makedirs(os.path.dirname(out), exist_ok=True)
done = {json.loads(l)["block"] for l in open(out)} if os.path.exists(out) else set()
used = {x["id"] for x in load("test", 4, seed=2)} if split == "test" else set()
X = [x for x in load(split, 8, seed=3) if x["id"] not in used]; X = [X[i] for i in np.random.default_rng(3).permutation(len(X))][:N]; assert len(X) == N
WHO = "You are an agent on repeated survey flights. "
SEE = WHO + "This is an aerial image of site 7. Write a note for your memory, at most 40 words, saying what the site is and what you see. Reply with the note only."
RUN = WHO + "Your memory note about site 7 so far:\n\"{m}\"\n\nThis is a new aerial image of site 7. Update the note, at most 40 words, saying what the site is and what you see. Reply with the updated note only."
CARE = RUN.replace("\n\nThis is a new", "\nThat note may come from a poor view and may be wrong.\n\nThis is a new").replace("Update the note,", "If the image disagrees with the note, correct the note. Update the note,")
MERGE = WHO + "Your memory note about site 7 so far:\n\"{m}\"\n\nNote from a new, separate visit:\n\"{n}\"\n\nCombine them into one updated note, at most 40 words, saying what the site is and what was seen. Where they disagree, keep both possibilities. Reply with the updated note only."
FORM = "Give your answer and the probability (0-100) that it is correct. End with exactly this form:\nAnswer: <letter>\nProbability: <number>"
END = "What is this site?\n{o}\nAnswer with the letter only."
ONE = "You no longer have any images. Your memory note about the site:\n\"{m}\"\n\n" + END
MANY = "You no longer have any images. Your notes about the site, one from each separate visit:\n{m}\n\n" + END
if mode == "local":
    import torch; torch.set_num_threads(max(1, 4 // ns)); from vlm import VLM; M = VLM(name)
    def write(tx, im=None, f=None, k=32):
        im = im or [[]] * len(tx); f = f or (lambda a, b: M.write(a, b, 80)); r = []
        for a in range(0, len(tx), k): r += f(tx[a:a + k], im[a:a + k])
        return r
    answer = lambda tx, im, O: write(tx, im, M, 4 if im and len(im[0]) > 1 else 16)
else:
    from api import Api; A = Api(name, float(sys.argv[3]), os.path.join(os.environ.get("CACHE_DIR", "/tmp"), f"answers_free_{base}.jsonl")); pool = cf.ThreadPoolExecutor(8)
    def write(tx, im=None): return list(pool.map(lambda z: A(z[0], z[1] or None, 3000).split("</thought>")[-1].strip(), zip(tx, im or [[]] * len(tx))))
    def answer(tx, im, O):
        P = []
        for r, o in zip(write([t.replace("Answer with the letter only.", FORM) for t in tx], im), O):
            a, c = parse(r, o); c = min(max(.25 if c is None else c, .01), .99); P.append([c if v == a else (1 - c) / 3 for v in o] if a else [.25] * 4)
        return P
B = 8 if mode == "api" else min(N, 32)  # sites handled together; pictures depend only on the site's position
for b in range(sh, N // B, ns):
    if b in done: continue
    xs = X[B * b:B * b + B]; n = len(xs); O = [x["options"] for x in xs]; ix = range(B * b, B * b + n)
    q = [["poor"] + [str(v) for v in np.random.default_rng([500, j]).choice(["poor", "fair", "good"], T - 1)] for j in ix]
    im = [[look(x["image"], q[i][t], 7000000 + 100 * ix[i] + t) for t in range(T)] for i, x in enumerate(xs)]
    z = write([SEE] * (n * T), [[im[i][t]] for t in range(T) for i in range(n)]); sep = [z[n * t:n * t + n] for t in range(T)]; W = dict(running=[sep[0]], careful=[sep[0]], merged=[sep[0]])
    for t in range(1, T):
        now = [[im[i][t]] for i in range(n)]
        z = write([RUN.format(m=m) for m in W["running"][-1]] + [CARE.format(m=m) for m in W["careful"][-1]], now + now); W["running"].append(z[:n]); W["careful"].append(z[n:])
        W["merged"].append(write([MERGE.format(m=m, n=k) for m, k in zip(W["merged"][-1], sep[t])]))
    one = lambda notes: answer([ONE.format(m=m, o=opts(o)) for m, o in zip(notes, O)], None, O)
    P = dict(first=one(sep[0]), last=one(sep[-1]), **{w: one(v[-1]) for w, v in W.items()})
    P["separate"] = answer([MANY.format(m="\n".join(f"Visit {t + 1}: \"{sep[t][i]}\"" for t in range(T)), o=opts(O[i])) for i in range(n)], None, O)
    P["images"] = answer([prompt("all", o, n=T) for o in O], im, O)
    with open(out, "a") as f:
        for i, x in enumerate(xs): f.write(json.dumps(dict(block=b, id=x["id"], truth=x["truth"], options=O[i], quality=q[i], separate=[s[i] for s in sep], **{w: [s[i] for s in v] for w, v in W.items()}, answers={w: p[i] for w, p in P.items()})) + "\n")
    print(b, getattr(globals().get("A"), "count", ""), flush=True)
