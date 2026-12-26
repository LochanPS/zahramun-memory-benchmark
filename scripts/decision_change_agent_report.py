"""Summarise decision_change_agent.py: steps to goal at 1, 2 and 4 looks per episode (100 = never)."""
import json,glob,numpy as np
D=[x for f in glob.glob('results/decision_change_pilot/ag_*.json') for x in json.load(open(f))]
def at(x,b,nl): # steps to goal (100 if never) at b looks per episode, linear between measured points
    p=sorted([(0,nl)]+[(r[2],r[1]) for r in x['frontier']]); return np.interp(b,*zip(*p))
for tr in('noise','mask'):
    for te in dict.fromkeys(x['test'] for x in D if x['train']==tr):
        E=[x for x in D if x['train']==tr and x['test']==te]; nl={x['seed']:x['frontier'][0] for x in E if x['method']=='no look'}
        print(f"trained on {tr}, tested on {te}: no looks win {np.mean([v[0] for v in nl.values()]):.2f} steps {np.mean([v[1] for v in nl.values()]):.0f}")
        for k in('random','every k steps','entropy','damage','mind'):
            e=[x for x in E if x['method']==k]; print(f"  {k:14s} AUROC {np.mean([x.get('auroc',np.nan) for x in e]):.2f} | steps at 1,2,4 looks/episode",[f"{np.mean(q):.0f} (sd {np.std(q):.0f})" for q in ([at(x,b,nl[x['seed']][1]) for x in e] for b in(1,2,4))],len(e))
