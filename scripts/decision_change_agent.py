"""Agent pilot: would one fresh reading change my own action? Needs trained agents in saves/.
Run once per seed: python scripts/decision_change_agent.py 0   (then 1, 2, 3)"""
# Silent damage: the quality flag always says "fine". Head learns whether ONE fresh reading would change the agent's own action.
import sys,glob,numpy as np,torch
sys.path.insert(0,'.'); torch.set_num_threads(1)
from stable_baselines3 import PPO
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score as auc
from zahramun.env.beacon_env import BeaconTrackingEnv as Env
seed=int(sys.argv[1]); ck=sorted(glob.glob(f'saves/checkpoints/frame_stack_ppo_*noise_i0_s{seed}/ckpt_140000_steps.zip')+glob.glob(f'saves/frame_stack_ppo_*noise_i0_s{seed}_*/**/*.zip',recursive=True)); 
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

import json; out=[]
lo=lambda p:np.log(p[:,1]+1e-9)-np.log(p[:,0]+1e-9) # log-odds, so scores near 1 still have an order
FAM={'noise':[('clean',0),('noise',1),('noise',3)],'mask':[('clean',0),('mask',.5),('mask',.85)]}; TEST={'noise':[('mask',.7),('blackout',8),('drift',1.)],'mask':[('noise',3),('decay',1.),('drift',1.)]}
for fam in FAM: # trained on ONE family only, tested on others
    q=[roll(m,i,200,s0=10**5,collect=True) for m,i in FAM[fam]]; X,Y,G,_=[np.concatenate(c) for c in zip(*q)]; J=np.random.RandomState(0).permutation(len(X))[:15000]; X,Y,G=X[J],Y[J],G[J]; mu,sd=X.mean(0),X.std(0)+1e-6; z=lambda A:np.clip((A-mu)/sd,-8,8)
    mk=lambda:MLPClassifier((64,64),early_stopping=True,max_iter=25,random_state=seed); H=mk().fit(z(X),Y); B=mk().fit(z(X),G>1)
    sc={'random':lambda A,l,R,x,f:R.rand(len(A)),'entropy':lambda A,l,R,x,f:-(np.exp(l)*l).sum(1),'damage':lambda A,l,R,x,f:lo(B.predict_proba(z(A))),'mind':lambda A,l,R,x,f:lo(H.predict_proba(z(A)))}
    for m,i in TEST[fam]:
        A,y,g,_=roll(m,i,100,s0=2*10**5,collect=True); l=A[:,-5:]; R=np.random.RandomState(0)
        for k,f in sc.items():
            v=f(A,l,R,None,None); fr=[roll(m,i,100,f,t,s0=3*10**5) for t in np.quantile(v,[.3,.5,.7,.8,.88,.94,.98])]
            out.append(dict(seed=seed,train=fam,test=m,method=k,auroc=float(auc(y,v)),flip=float(y.mean()),frontier=[list(map(float,r)) for r in fr]))
        out.append(dict(seed=seed,train=fam,test=m,method='every k steps',frontier=[list(map(float,roll(m,i,100,s0=3*10**5,every=e))) for e in(1,2,3,4,6,9,14,25)]))
        out.append(dict(seed=seed,train=fam,test=m,method='no look',frontier=[list(map(float,roll(m,i,100,s0=3*10**5)))]))
        json.dump(out,open(f'results/decision_change_pilot/ag_{seed}.json','w')); print(fam,m,flush=True)
print('done')
