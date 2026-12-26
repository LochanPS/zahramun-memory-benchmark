"""Train and compare the RAG add-ons. Needs the .npy features that decision_change_rag.py writes (not committed)."""
import json,glob,re,string,numpy as np,warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler as SS
from sklearn.pipeline import make_pipeline as mp
from sklearn.metrics import roc_auc_score as auc
H='results/decision_change_pilot/'; F=sorted(glob.glob(H+'mind_?.json')); M=[x for f in F for x in json.load(open(f))]; X=np.concatenate([np.load(f[:-4]+'npy') for f in F]).astype(np.float32)
n=lambda s:' '.join(re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split())
same=lambda a,b:bool(n(a) and n(b) and (n(a) in n(b) or n(b) in n(a)))
K=np.array([m['kind'] for m in M]); I=np.array([m['id'] for m in M]); lp=np.array([m['lp'] for m in M]); cov=np.array([m['cover'] for m in M])
flip=np.array([0 if m['kind']=='full' else (1-same(m['a'],m['ref']) if 'ref' in m else -1) for m in M]); right=np.array([any(same(m['a'],g) for g in m['gold']) for m in M])
print({k:(int((K==k).sum()),'changed',round(flip[K==k].mean(),2),'right',round(right[K==k].mean(),2)) for k in dict.fromkeys(K)})
ids=np.unique(I[I<1000]); res={}; L=8
for rep in range(6):
    p=np.random.RandomState(rep).permutation(ids); tr,cal,te=np.split(p,[int(.55*len(p)),int(.75*len(p))]); A=np.isin(I,tr)&(K!='unanswerable'); XX=X.reshape(len(X),-1); XQ=X[:,:4].reshape(len(X),-1) # XQ: before answering only
    fit=lambda Z,y,m:mp(SS(),LR(C=3e-4,max_iter=300)).fit(Z[m],y[m]).predict_proba(Z)[:,1]
    hid=(K!='full').astype(int); U=np.unique(I[I>=1000]); ut=np.random.RandomState(rep).permutation(U)[:len(U)//2]
    s={'own confidence':-lp,'question words in passage':-cov,'head: something was hidden':fit(XX,hid,A),'head: my answer would change':fit(XX,flip,A),'  same, before answering':fit(XQ,flip,A)}
    s['(oracle labels) unanswerable']=fit(XX,(K=='unanswerable').astype(int),(np.isin(I,tr)&(K=='full'))|np.isin(I,ut))
    r=lambda v:np.argsort(np.argsort(v))/len(v); s['mind head + own confidence']=np.maximum(r(s['head: my answer would change']),r(-lp))
    T=np.isin(I,te); C=np.isin(I,cal)&(K=='full'); UU=(K=='unanswerable')&~np.isin(I,ut)
    for k,v in s.items():
        t=np.quantile(v[C],.8); acc=v<=t; f=lambda m:(acc[m]&~right[m]).mean(); q=T&(K!='full')
        res.setdefault(k,[]).append([auc(flip[q],v[q]),auc(np.r_[np.zeros((T&(K=='full')).sum()),np.ones(UU.sum())],np.r_[v[T&(K=='full')],v[UU]]),f(T&(K=='hid_support')),f(UU),f(T&(K=='full')),acc[T&(K=='full')].mean(),(acc&right)[T&(K=='full')].mean()])
print(f"{'':32s}",'change AUROC | unans AUROC | silent: support hidden | silent: unanswerable (unseen) | silent clean | accepted clean | right kept')
for k,v in res.items(): print(f'{k:32s}',np.mean(v,0).round(3),'sd',np.std(v,0)[[0,1,3]].round(2))
