"""First exploratory pilot (EuroSAT, 3 seeds). Superseded by notebooks/colab_damage_aware.py.\nKept because it holds the damage-detection AUROC numbers. Run: python scripts/damage_gate_pilot.py 8"""
import sys,json,time,numpy as np,torch
from pathlib import Path
R=Path(__file__).resolve().parents[1]; S=Path('saves/damage_pilot'); S.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(R/'scripts'))
import track_c_depth as D, reliability_common as rc
from track_c_vision import AXES,degrade
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
torch.set_num_threads(4)
EP=int(sys.argv[1]); SEEDS=[0,1,2]
cfg=D.DATASETS['eurosat']; dd=R/'data/eurosat'
Xu,Y=D.load_split_ds('train',dd,cfg); Xtu,Yte=D.load_split_ds('test',dd,cfg)
perm=np.random.RandomState(12345).permutation(len(Xu)); nv=int(.1*len(Xu)); v,t=perm[:nv],perm[nv:]
f=lambda a:(a/255.).astype(np.float32)
Xv,Yv,Xtr,Ytr,Xte=f(Xu[v]),Y[v],f(Xu[t]),Y[t],f(Xtu)
fl=Xtr.reshape(-1,3); mean=fl.mean(0,dtype=np.float64).reshape(1,1,1,3).astype(np.float32); std=(fl.std(0,dtype=np.float64)+1e-6).reshape(1,1,1,3).astype(np.float32)
CL=torch.channels_last
def fast_train(seed,X,Yt):
    torch.manual_seed(seed);rs=np.random.RandomState(seed)
    m=D.build_resnet().to(memory_format=CL);xb=D.norm_t(X,mean,std);yb=torch.from_numpy(Yt)
    n=len(xb)//128;opt=torch.optim.AdamW(m.parameters(),lr=3e-3,weight_decay=5e-4)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=EP*n);lossf=torch.nn.CrossEntropyLoss()
    for ep in range(EP):
        m.train();pm=torch.randperm(len(xb));tot=0
        for i in range(n):
            j=pm[i*128:(i+1)*128];xa=D.augment(xb[j],rs).contiguous(memory_format=CL)
            with torch.autocast('cpu',torch.bfloat16): o=m[:-1](xa)
            l=lossf(m[-1](o.float()),yb[j]);opt.zero_grad();l.backward();opt.step();sch.step();tot+=float(l.detach())
        print(f'  seed {seed} ep {ep} {tot/n:.3f}',flush=True)
    return m.eval()
def fwd(m,X):
    L=[];F=[]
    with torch.no_grad():
        for i in range(0,len(X),256):
            h=D.norm_t(X[i:i+256],mean,std).contiguous(memory_format=CL);fs=[]
            for k,l in enumerate(m):
                with torch.autocast('cpu',torch.bfloat16,enabled=k<len(m)-1): h=l(h if k<len(m)-1 else h.float())
                if k in(2,3,4,5,6): h=h.float(); fs.append(torch.cat([h.mean((2,3)),h.std((2,3))],1))
            L.append(h.numpy());F.append([q.numpy() for q in fs])
    return np.concatenate(L),[np.concatenate([a[j] for a in F]) for j in range(5)]
class Maha:  # per-layer, fitted on CLEAN training features only
    def fit(s,F):
        s.p=[]
        for a in F:
            mu=a.mean(0);sd=a.std(0)+1e-6;z=(a-mu)/sd
            C=np.cov(z.T)+0.05*np.eye(z.shape[1]); s.p.append((mu,sd,np.linalg.inv(C)))
        return s
    def __call__(s,F):
        o=[]
        for a,(mu,sd,P) in zip(F,s.p):
            z=(a-mu)/sd; o.append(np.log(np.einsum('ij,jk,ik->i',z,P,z)+1e-9))
        return np.stack(o,1)
def lf(L):  # output-only features
    p=D.softmax(L);sp=np.sort(p,1);sl=np.sort(L,1)
    return np.stack([sl[:,-1],sl[:,-1]-sl[:,-2],np.log(np.exp(L-L.max(1,keepdims=True)).sum(1))+L.max(1),-(p*np.log(p+1e-12)).sum(1),sp[:,-1]],1)
def ev(c,ok): 
    hi=c>=.9
    return dict(acc=ok.mean(),conf=c.mean(),ece=rc.expected_calibration_error(c,ok),cerr=(hi&~ok).mean(),cov9=hi.mean(),aurc=rc.risk_coverage(c,ok)['aurc'])
def blend(L,w):
    return .1+(1-w)*(D.softmax(L).max(1)-.1)          # shrink toward 1/K
def gw(g,ref): # label-free, corruption-free gate: 0 inside clean-val range, ->1 beyond it
    q=np.quantile(ref,.95); sc=q-np.median(ref); return 1-np.exp(-np.maximum(0,g-q)/sc)
def train_aug(seed,ck):
    if ck.exists():
        m=D.build_resnet();m.load_state_dict(torch.load(ck));m.eval();return m
    # ordinary hard-label corruption training; NO noise axis -> noise family stays unseen
    rs=np.random.RandomState(500+seed); X=Xtr.copy()
    axs=['cloud','resolution','band_dropout']; grp=rs.randint(0,2*len(axs),len(X))
    for i,a in enumerate(axs):
        lv=[l for l in AXES[a]]; idx=np.where(grp==i)[0]; pick=rs.randint(0,len(lv),len(idx))
        for j,l in enumerate(lv):
            k=idx[pick==j]
            if len(k): X[k]=degrade(Xtr[k],a,l,rs)
    m=fast_train(seed,X,Ytr); torch.save(m.state_dict(),ck); return m
Xtr,Ytr=Xtr[:10000],Ytr[:10000]
corr={c:D.load_corruption(c,dd,cfg) for c in D.CORRUPTIONS}
FAM={'nonoise':['cloud','resolution','band_dropout'],'all4':['cloud','resolution','band_dropout','noise']}
out={}; P={}; PV=[]; PY={}
for s in SEEDS:
    t0=time.time(); ck=S/f'm{s}_{EP}.pt'
    if ck.exists(): m=D.build_resnet();m.load_state_dict(torch.load(ck));m.eval()
    else: m=fast_train(s,Xtr,Ytr); torch.save(m.state_dict(),ck)
    print('trained',s,time.time()-t0,flush=True)
    sub=np.random.RandomState(s).choice(len(Xtr),6000,replace=False)
    mh=Maha().fit(fwd(m,Xtr[sub])[1])
    Lv,Fv=fwd(m,Xv); T=D.fit_temperature(Lv,Yv); thr=np.quantile(mh(Fv).max(1),.95)
    heads={}
    for fam,axs in FAM.items():
        LL=[Lv];GG=[mh(Fv)];YY=[Yv]
        for ax in axs:
            for lv in list(AXES[ax]):
                if float(lv)==0 and ax!='resolution': continue
                l,g=fwd(m,degrade(Xv,ax,lv,np.random.RandomState(77+s)));LL.append(l);GG.append(mh(g));YY.append(Yv)
        nrep=len(LL)-1
        w=np.concatenate([np.full(len(Yv),nrep)]+[np.ones(len(Yv))]*nrep) # clean:degraded 1:1
        L=np.concatenate(LL);G=np.concatenate(GG);yy=np.concatenate(YY);ok=L.argmax(1)==yy
        Ts=np.geomspace(.3,30,80); Td=Ts[np.argmin([-(w*np.log(D.softmax(L,q)[np.arange(len(yy)),yy]+1e-12)).mean() for q in Ts])]
        mk=lambda X:make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000)).fit(X,ok,logisticregression__sample_weight=w)
        heads[fam]=dict(Td=float(Td),out=mk(lf(L)),full=mk(np.concatenate([lf(L),G],1)))
    tests={'clean':(Xte,Yte)}
    tests.update({c:(f(a),b) for c,(a,b) in corr.items()})
    ma=train_aug(s,S/f'a{s}_{EP}.pt'); print('aug trained',s,time.time()-t0,flush=True)
    mha=Maha().fit(fwd(ma,Xtr[sub])[1]); gva=mha(fwd(ma,Xv)[1]).max(1); gv=mh(Fv).max(1); PV.append(D.softmax(Lv))
    dc=mh(fwd(m,Xte)[1])
    for n,(X,y) in tests.items():
        L,F=fwd(m,X);g=mh(F);ok=L.argmax(1)==y;P.setdefault(n,[]).append(D.softmax(L))
        r=out.setdefault(n,{})
        def add(k,c): r.setdefault(k,[]).append({a:float(b) for a,b in ev(c,ok).items()}); allc.setdefault(k,[]).append(c);
        allc=out.setdefault('_pool',{}).setdefault(str(s),{})
        allc.setdefault('ok',[]).append(ok)
        add('raw',D.softmax(L).max(1)); add('T_clean',D.softmax(L,T).max(1))
        add('gate_only',blend(L,gw(g.max(1),gv)))
        PY[n]=y
        La,Fa=fwd(ma,X);oka=La.argmax(1)==y;ga=mha(Fa).max(1)
        for k,c in(('AUG_raw',D.softmax(La).max(1)),('AUG_gate',blend(La,gw(ga,gva)))):
            r.setdefault(k,[]).append({a:float(b) for a,b in ev(c,oka).items()})
        r.setdefault('auroc_damage',[]).append(float(roc_auc_score(np.r_[np.zeros(len(dc)),np.ones(len(g))],np.r_[dc.max(1),g.max(1)])))
        r.setdefault('flag5',[]).append(float((g.max(1)>thr).mean()))
        for fam,h in heads.items():
            add('T_degr:'+fam,D.softmax(L,h['Td']).max(1))
            add('head_out:'+fam,h['out'].predict_proba(lf(L))[:,1])
            add('head_full:'+fam,h['full'].predict_proba(np.concatenate([lf(L),g],1))[:,1])
    print('eval',s,time.time()-t0,'T',T,{k:h['Td'] for k,h in heads.items()},flush=True)
H=lambda p:-(p*np.log(p+1e-12)).sum(-1)
mi={n:H(np.mean(q,0))-np.mean([H(x) for x in q],0) for n,q in P.items()}
print('\nDAMAGE DETECTION  AUROC vs clean: featdist | ensembleMI(K=3) | flagged@5%FPR')
for n in P:
    if n!='clean': print(f"{n:18s} {np.mean(out[n]['auroc_damage']):.3f} {roc_auc_score(np.r_[np.zeros(len(mi['clean'])),np.ones(len(mi[n]))],np.r_[mi['clean'],mi[n]]):.3f} {np.mean(out[n]['flag5']):.3f}")
miv=H(np.mean(PV,0))-np.mean([H(x) for x in PV],0)
for n,q in P.items():
    m_=np.mean(q,0);ok=m_.argmax(1)==PY[n];c=m_.max(1)
    out[n]['ENS_raw']=[{a:float(b) for a,b in ev(c,ok).items()}]*2
    out[n]['ENS_MIgate']=[{a:float(b) for a,b in ev(.1+(1-gw(mi[n],miv))*(c-.1),ok).items()}]*2
ks=[k for k in out['clean'] if ':' in k or k in('raw','T_clean','gate_only','ENS_raw','ENS_MIgate','AUG_raw','AUG_gate')]
for mt in('acc','cerr','ece','cov9','aurc'):
    print('\n'+mt);print(' '*18,*[f'{k[:16]:>17s}' for k in ks])
    for n in P: print(f"{n:15s}{np.mean([q['acc'] for q in out[n]['raw']]):.2f}",*[f"{np.mean([q[mt] for q in out[n][k]]):8.3f}±{np.std([q[mt] for q in out[n][k]],ddof=1):.3f}   " for k in ks])
    if 0: print('POOLED ALL        ',*[f"{np.mean([ev(np.concatenate(p[k]),np.concatenate(p['ok']))[mt] for p in out['_pool'].values()]):8.3f}         " for k in ks])
out.pop('_pool');json.dump(out,open(S/'pilot.json','w'),indent=1)
