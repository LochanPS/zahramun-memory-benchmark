"""Analyse the items written by rag_evidence_checks.py: accepted-and-wrong rate when 80% of clean questions are accepted."""
import json,glob,numpy as np
R=[x for f in sorted(glob.glob('results/track_e_evidence_checks/items_*.json')) for x in json.load(open(f))]
K=list(dict.fromkeys(x['kind'] for x in R)); print({k:(sum(x['kind']==k for x in R),round(np.mean([x['ok'] for x in R if x['kind']==k]),2)) for k in K})
sig=['mean_lp','min_lp','gain','entail','q_cover','a_cover']; pct=lambda ref,x:(np.searchsorted(np.sort(ref),x,side='right')+1)/(len(ref)+1)
g=lambda x:'num' if x['num'] else ('cap' if x['cap'] else 'low')
X={k:[x for x in R if x['kind']==k] for k in K}; V=X['setup']; rs=np.random.RandomState(0)
def P(ref,D,s,by):
    f=np.array([x[s] for x in ref],float); d=np.array([x[s] for x in D],float); jit=1e-9; o=pct(f,d)
    if by:
        for t in('num','cap','low'):
            j=np.array([g(x)==t for x in ref]); i=np.array([g(x)==t for x in D])
            if i.any() and j.any(): w=j.sum()/(j.sum()+20); o[i]=w*pct(f[j],d[i])+(1-w)*o[i]
    return o
rules={s:(lambda ref,D,s=s:P(ref,D,s,0)) for s in sig}
def mn(ss,by): return lambda ref,D:np.min([P(ref,D,s,by) for s in ss],0)
rules['LINK all']=mn(sig,0); rules['LINK all +type']=mn(sig,1); rules['LINK lp,gain,entail']=mn(['mean_lp','gain','entail'],0); rules['LINK +type']=mn(['mean_lp','gain','entail'],1)
rules['AVERAGE all']=lambda ref,D:np.mean([P(ref,D,s,0) for s in sig],0)
T=[k for k in K if k!='setup']; print('silent errors at 80% clean acceptance (accepted & wrong) | accepted & right on clean | mean over the damaged sets'); print(' '*20,T)
for n,fn in rules.items():
    acc={k:[] for k in T}; use=[]
    for rep in range(20): # random split of the clean set-up questions: references / threshold
        p=rs.permutation(len(V)); a=[V[i] for i in p[:len(V)//2]]; b=[V[i] for i in p[len(V)//2:]]; e=lambda D:fn(a,D)+1e-6*np.array([x['mean_lp'] for x in D])
        th=np.quantile(e(b),.2)
        for k in T: z=e(X[k])>=th; ok=np.array([x['ok'] for x in X[k]]); acc[k].append((z&~ok).mean()); use+= [(z&ok).mean()] if k=='clean' else []
    m=[np.mean(acc[k]) for k in T]; bad=[v for k,v in zip(T,m) if k!='clean']; print(f'{n:20s}',np.round(m,3),f'| {np.mean(use):.3f} | {np.mean(bad):.3f}')
