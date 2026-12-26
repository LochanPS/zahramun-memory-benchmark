"""Runs the pilot described in PLAN.md. Start several copies at once: each takes the next unfinished job.
  python memory_threshold/run.py --models DIR --out results/memory_threshold/raw [--set main|strong] [--tiny]"""
import argparse, gzip, json, os, pickle, random, time
import torch
from engine import Engine
from world import *

ap = argparse.ArgumentParser()
ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--set", default="main")
ap.add_argument("--main", default="Qwen2.5-0.5B-Instruct"); ap.add_argument("--second", default="Qwen3-0.6B"); ap.add_argument("--strong", default="Qwen2.5-1.5B-Instruct")
ap.add_argument("--threads", type=int, default=1); ap.add_argument("--tiny", action="store_true")
A = ap.parse_args(); torch.set_num_threads(A.threads); os.makedirs(A.out, exist_ok=True)
T = 3 if A.tiny else 20
N = 4 if A.tiny else (30 if A.set == "strong" else 48)
TEST_SEED, CAL_SEED = (900, 901) if A.tiny else (111, 222)   # 900-902 are the development seeds
FULL, MID = [.03, .1, .2, .35, .5], [.1, .2, .35]
HOWS = ["crude", "realistic"]

if A.set == "main":
    JOBS = [("cal", a, R, h, None) for h in HOWS for a, R in [("indep", 5), ("varied", 5), ("mixed", 5), ("second", 5), ("indep", 3), ("indep", 9), ("indep", 1)]]
    JOBS += [("run", a, 5, h, [.2] if (a, h) == ("mixed", "crude") else MID) for h in HOWS for a in ("mixed", "indep", "varied")]  # see PLAN.md, second change
    JOBS += [("run", "second", 5, h, [.2]) for h in HOWS]
    JOBS += [("run", "indep", 3, h, MID) for h in HOWS] + [("run", "one", R, h, FULL) for h in HOWS for R in (9, 5, 3, 1)] + [("log", "log", 0, "none", None)]
else:
    JOBS = [("cal", "indep", R, h, None) for h in HOWS for R in (3, 9)] + [("run", "one", R, h, [.2]) for h in HOWS for R in (9, 3)]

ENG = {}
def eng(which):
    if A.set == "strong": which = "strong"
    if which not in ENG: ENG[which] = Engine(f"{A.models}/{getattr(A, which)}", seed=SEED, batch_tokens=6000 if A.threads < 9 else 60000)
    return ENG[which]

def repair(arm, mems, n, r):
    """For each memory (list of copies) return n repaired notes."""
    if arm in ("one", "indep"): return eng("main").gen([prompt(c) for c in mems], n)
    if arm == "second": return eng("second").gen([prompt(c) for c in mems], n)
    out = [[None] * n for _ in mems]                     # varied: own copy order and own wording for every repair
    for w in ("main", "second"):                         # mixed: as varied, and repairs 2 and 4 use the second model
        slot = [(i, k) for i in range(len(mems)) for k in range(n) if (arm == "mixed" and k % 2 == 1) == (w == "second")]
        if slot:
            o = eng(w).gen([prompt(mems[i], k % 3, r.sample(range(len(mems[i])), len(mems[i]))) for i, k in slot])
            for (i, k), x in zip(slot, o): out[i][k] = x[0]
    return out

def do_cal(arm, R, how):
    M = 6 if A.tiny else 150 if A.set == "strong" else 300; F = facts(M, CAL_SEED); r = random.Random(f"cal{R}{how}"); mems = []
    for i, f in enumerate(F):
        c = [note(f, f["true"])] * R
        if i >= M // 3 and R > 1:                        # one third stay clean; the rest get one step of damage
            while True:
                p = r.uniform(.02, .6); hit = [k for k in range(R) if r.random() < p]
                if 0 < len(hit) < R: break
            for k in hit: c[k] = damage(f, c[k], how, r)
            if how == "crude" and r.random() < .3:       # sometimes the damaged copies agree on one wrong value
                for k in hit: c[k] = c[hit[0]]
        mems.append(c)
    n = {9: 2, 1: 5}.get(R, R); out = repair(arm, mems, n, r)
    return [dict(f=f, inp=[read(f, x) for x in c], out=[read(f, x) for x in o], txt=o) for f, c, o in zip(F, mems, out)]

def do_run(arm, R, how, ps):
    F = facts(N, TEST_SEED); r = random.Random(f"{arm}{R}{how}"); rows = []
    live = {(p, i): [note(f, f["true"])] * R for p in ps for i, f in enumerate(F)}
    ck, start = f"{A.out}/{A.set}_{arm}_{R}_{how}.ckpt", 1    # saved after every step, so a stopped job goes on where it was
    if os.path.exists(ck): start, live, rows = pickle.load(open(ck, "rb")); start += 1
    for t in range(start, T + 1):
        r = random.Random(f"{arm}{R}{how}{t}")
        for (p, i), c in live.items():                   # damage has its own seed, so every arm meets the same accidents
            d = random.Random(f"dmg{how}{R}{p}{i}{t}")
            for k in range(R):
                u, q = d.random(), random.Random(d.random())
                if u < p: c[k] = damage(F[i], c[k], how, q)
        for (p, i) in list(live):                        # no copy holds the fact any more: lost for good
            if all(read(F[i], x) != F[i]["true"] for x in live[p, i]): rows.append(dict(p=p, i=i, t=t, lost=1)); del live[p, i]
        keys = list(live)
        if not keys: break
        out = repair(arm, [live[k] for k in keys], 1 if arm == "one" else R, r)
        for (p, i), o in zip(keys, out):
            before = [read(F[i], x) for x in live[p, i]]; live[p, i] = o * R if arm == "one" else list(o)
            rows.append(dict(p=p, i=i, t=t, inp=before, out=[read(F[i], x) for x in o], s=alive(F[i], live[p, i]), txt=o[0]))
            if all(read(F[i], x) != F[i]["true"] for x in o): del live[p, i]
        pickle.dump((t, live, rows), open(ck + "2", "wb")); os.replace(ck + "2", ck)
    return rows

def do_log():
    """Raw log, two versions. safe: dated, undamaged, append-only log of 12 facts with their older values. hurt: copies damaged at the
    same rate, never rewritten, read once by the model after 5, 10 and 20 steps."""
    F = facts(N, TEST_SEED); r = random.Random("log"); rows = []; qs = []
    for i, f in enumerate(F):
        G = [f] + r.sample([g for g in F if g["name"] != f["name"]], min(11, N - 1))
        E = [(d, note(g, g[k])) for g in G for k, d in (("stale", r.randint(1, 40)), ("true", r.randint(41, 90)))]
        qs.append("This is a log of notes. Later entries replace earlier ones.\n" + "\n".join(f"Day {d}: {x}" for d, x in sorted(E)) + f"\nWhat is the newest note about this: {KINDS[f['kind']].format(n=f['name'], v='...')} Reply with that note only, in one short sentence with the exact value.")
    for i, (f, o) in enumerate(zip(F, eng("main").gen(qs, 5))): rows.append(dict(kind="safe", i=i, ok=[float(read(f, x) == f["true"]) for x in o], txt=o[0]))
    for how in HOWS:
        for R in (3, 5, 9):
            for p in FULL:
                mem = []
                for i, f in enumerate(F):
                    c = [note(f, f["true"])] * R
                    for t in range(1, T + 1):
                        d = random.Random(f"dmg{how}{R}{p}{i}{t}")
                        for k in range(R):
                            u, q = d.random(), random.Random(d.random())
                            if u < p: c[k] = damage(f, c[k], how, q)
                        if t in (5, 10, 20): mem.append((i, t, list(c)))
                if not mem: continue
                for (i, t, c), o in zip(mem, eng("main").gen([prompt(c) for _, _, c in mem])):
                    rows.append(dict(kind="hurt", how=how, R=R, p=p, i=i, t=t, code=alive(F[i], c), ok=float(read(F[i], o[0]) == F[i]["true"])))
    return rows

for x in os.listdir(A.out):   # free the jobs of workers that died
    if x.endswith(".lock"):
        try:
            if not os.path.exists(f"/proc/{open(A.out + '/' + x).read() or 0}"): os.remove(A.out + "/" + x)
        except FileNotFoundError: pass
for n, (kind, arm, R, how, ps) in enumerate(JOBS):
    name = f"{A.out}/{A.set}_{kind}_{arm}_{R}_{how}"
    if os.path.exists(name + ".jsonl.gz"): continue
    try: fd = os.open(name + ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError: continue
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    SEED = n + 1; t0 = time.time()
    for e in ENG.values(): e.g.manual_seed(SEED); e.calls = e.tok_in = e.tok_out = 0
    rows = do_cal(arm, R, how) if kind == "cal" else do_run(arm, R, how, ps) if kind == "run" else do_log()
    head = dict(job=[kind, arm, R, how], secs=round(time.time() - t0), use={k: [e.calls, e.tok_in, e.tok_out] for k, e in ENG.items()})
    with gzip.open(name + ".tmp", "wt") as g: g.write("\n".join(json.dumps(x) for x in [head] + rows))
    os.replace(name + ".tmp", name + ".jsonl.gz"); os.remove(name + ".lock"); print(head, flush=True)
