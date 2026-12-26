"""Decision-risk check, memory agent (docs/RESEARCH_PLAN.md, Amendment 5). Set up on clean episodes only.
risk = (1-u) * own uncertainty + u * share of believable alternatives that change the action.
Run once per seed: python scripts/decision_risk_agent.py 0   (then 1, 2, 3), then decision_risk_agent.py report"""
import sys,glob,numpy as np,torch
sys.path.insert(0,'.'); torch.set_num_threads(1)
from stable_baselines3 import PPO
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score as auc
from zahramun.env.beacon_env import BeaconTrackingEnv as Env
seed=int(sys.argv[1]) if sys.argv[1]!='report' else 0; ck=sorted(glob.glob(f'saves/checkpoints/frame_stack_ppo_*noise_i0_s{seed}/ckpt_140000_steps.zip')+glob.glob(f'saves/frame_stack_ppo_*noise_i0_s{seed}_*/**/*.zip',recursive=True)); 
if not ck: sys.exit('no checkpoint')
P=PPO.load(ck[0],device='cpu').policy
def pol(X):
    with torch.no_grad():
        t=torch.as_tensor(np.asarray(X,np.float32)); f=P.extract_features(t); f=f[0] if isinstance(f,tuple) else f; h=P.mlp_extractor.forward_actor(f); l=P.action_net(h).log_softmax(-1)
    return l.numpy(),h.numpy()
def see(e,o): o=o.copy(); o[4]=1.; return o
def fresh(e,s): s=s.copy(); s[-4:-2]=np.array(e.beacon)/(e.grid_size-1); return s
def roll(mech,inten,n,score=None,thr=None,s0=0,every=None,collect=False):
    E=[Env(mechanism=mech,intensity=inten,seed=s0+i) for i in range(n)]; st=[]; R=np.random.RandomState(s0+7)
    for e in E: o=see(e,e.reset()[0]); st.append(np.tile(o,4))
    live=list(range(n)); win=np.zeros(n); T=np.zeros(n); looks=0; steps=0; D=[]
    while live:
        X=np.array([st[i] for i in live]); F=np.array([fresh(E[i],st[i]) for i in live]); l,h=pol(X); lf,_=pol(F); a=l.argmax(1)
        if collect: D.append((np.c_[X,h,l],a!=lf.argmax(1),np.abs(X-F).sum(1)*10,-l.max(1)))
        if score is not None or every:
            k=(np.array([(E[i].t%every)==0 for i in live]) if every else score(np.c_[X,h,l],l,R,X,F)>thr); a=np.where(k,lf.argmax(1),a); looks+=k.sum()
            for j in np.where(k)[0]: st[live[j]]=F[j]
        steps+=len(live); nl=[]
        for j,i in enumerate(live):
            o,_,d,tr,_=E[i].step(int(a[j])); st[i]=np.r_[st[i][6:],see(E[i],o)]; T[i]+=1
            if d: win[i]=1
            elif not tr: nl.append(i)
        live=nl
    return (win.mean(),np.where(win>0,T,100).mean(),looks/n) if not collect else [np.concatenate(q) for q in zip(*D)]


import json; from pathlib import Path; from sklearn.neighbors import KDTree
OUT=Path('results/decision_risk'); OUT.mkdir(parents=True,exist_ok=True); OLD='results/decision_change_pilot/ag_%d.json'
if sys.argv[1]=='report':
    ex=json.load(open(OUT/'agent_0.json')); T=list(dict.fromkeys(x['test'] for x in ex)); at=lambda x,nl:float(np.interp(4,*zip(*sorted([(0,nl)]+[(r[2],r[1]) for r in x['frontier']]))))
    A=[]
    for s in range(4):
        old=json.load(open(OLD%s)); new=json.load(open(OUT/f'agent_{s}.json')); nl={x['test']:x['frontier'][0][1] for x in old if x['method']=='no look'}
        A.append([[np.mean([at(x,nl[t]) for x in D if x['method']==m and x['test']==t]) for t in T] for D,m in((old,'random'),(old,'entropy'),(old,'damage'),(new,'own uncertainty'),(new,'u only'),(new,'alternatives only'),(new,'risk'))])
    A=np.array(A); print('average steps to the goal at 4 looks per episode |',T,'| mean | per agent')
    for k,m in enumerate(('random','entropy','learned damage detector','own uncertainty (1-p)','u only (ablation)','alternatives only (ablation)','DECISION RISK')): print(f'{m:30s}',A[:,k].mean(0).round(0),f'{A[:,k].mean():.1f}',A[:,k].mean(1).round(1))
    M=A.mean(2); w=[bool(r[6]<min(r[1],r[2],r[3])) for r in M]; print('risk beats own uncertainty (both forms) and the damage detector, per agent:',w,'-> PASS' if sum(w)>=3 else '-> FAIL'); sys.exit()
c=np.concatenate([roll('clean',0,600,s0=10**5+k*1000,collect=True)[0][:,:24] for k in range(3)]); c=c[np.random.RandomState(0).permutation(len(c))]; h=len(c)//2
mu,sd=c.mean(0),c.std(0)+1e-3; tree=KDTree((c[:h]-mu)/sd); ref=np.sort(tree.query((c[h:]-mu)/sd)[0][:,0]); E0=[2,8,14,20]
def parts(A):
    X=A[:,:24]; l=A[:,-5:]; a=l.argmax(1); d=tree.query((X-mu)/sd)[0][:,0]; u=(np.searchsorted(ref,d)/len(ref))**4
    R=np.random.RandomState(1); ch=np.zeros(len(X)); alts=[X[:,[e,e+1]] for e in E0]+[R.randint(0,11,(len(X),2))/10 for _ in range(4)]
    for t in alts:
        Z=X.copy()
        for e in E0: Z[:,[e,e+1]]=t
        ch+=pol(Z)[0].argmax(1)!=a
    return 1-np.exp(l.max(1)),u,ch/len(alts)
sc={'own uncertainty':lambda p:p[0],'u only':lambda p:p[1],'alternatives only':lambda p:p[2],'risk':lambda p:(1-p[1])*p[0]+p[1]*p[2]}; out=[]
for m,i in(('mask',.7),('blackout',8),('drift',1.),('noise',3),('decay',1.)):
    A,y,g,_=roll(m,i,100,s0=2*10**5,collect=True); PA=parts(A)
    for k,f in sc.items():
        J=lambda v,r:v+1e-6*r.rand(len(v)) # breaks ties at random, so tied scores can still be split
        v=J(f(PA),np.random.RandomState(0)); fr=[roll(m,i,100,lambda A,l,R,x,q:J(f(parts(A)),R),t,s0=3*10**5) for t in np.quantile(v,[.3,.5,.7,.8,.88,.94,.98])]
        out.append(dict(seed=seed,test=m,method=k,auroc=float(auc(y,v)),frontier=[list(map(float,r)) for r in fr]))
    json.dump(out,open(OUT/f'agent_{seed}.json','w')); print(m,{x['method']:round(x['auroc'],2) for x in out[-4:]},flush=True)
print('done')
