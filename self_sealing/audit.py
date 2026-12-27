"""Does an agent that grades its memory by what it re-checks fool itself? Uses the rule-based runs. python self_sealing/audit.py"""
import json, numpy as np
for n in ("targeted", "random", "oldest"):
    R = json.load(open(f"results/self_sealing/rule_{n}.json")); D = len(R[0]["steps"]); A = []
    for d in range(D):
        seen, true, no = [], [], []
        for r in R:
            s = r["steps"][d]; ok = [s["says_yes"][x] == r["has"][x] for x in range(12)]; true += ok; no += [ok[x] for x in range(12) if not s["says_yes"][x]]
            seen += [s["says_yes"][x] == f for x, f in zip(s["rooms"], s["found"])]  # what the agent itself would score: did the search agree with the note?
        A.append((np.mean(seen), np.mean(true)))
    print(n, "agent's own score by day", [round(float(a), 2) for a, _ in A], "| real accuracy", [round(float(b), 2) for _, b in A])
