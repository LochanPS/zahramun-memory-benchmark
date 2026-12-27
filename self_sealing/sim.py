"""40 places, 30% hold a useful item. First look good or bad. Afterwards the agent goes only where its note says 'item here', plus ONE spare recheck a day.
Notes are perfectly honest and perfectly weighed (Bayes), so copying plays no part. Miss / false-alarm rates by view quality."""
import numpy as np
MISS={0:.6,1:.12}; FALSE={0:.12,1:.03}; PRI=.3; N=40; D=20; W=4000
def run(pol,seed,skew=True):
    g=np.random.default_rng(seed); has=g.random((W,N))<PRI; L=np.full((W,N),np.log(PRI/(1-PRI))); seen=np.zeros((W,N)); r=np.arange(W)
    def look(mask,q):
        pos=np.where(has,g.random((W,N))>np.vectorize(MISS.get)(q),g.random((W,N))<np.vectorize(FALSE.get)(q)); m=np.vectorize(MISS.get)(q); f=np.vectorize(FALSE.get)(q)
        return np.where(mask,np.where(pos,np.log((1-m)/f),np.log(m/(1-f))),0)
    q=(g.random((W,N))<.5).astype(int); L+=look(np.ones((W,N),bool),q); w0=(L>0)!=has; miss0=w0&has; fa0=w0&~has
    for d in range(D):
        go=L>0; vis=go.copy(); no=~go
        if pol!="none":
            s=dict(random=g.random((W,N)),oldest=-seen+1e-3*g.random((W,N)),targeted=L+1e-6*g.random((W,N)))[pol]; k=np.where(no,s,-1e9).argmax(1); vis[r,k]=no[r,k]
        seen=np.where(vis,d+1,seen); L+=look(vis,(g.random((W,N))<.5).astype(int))
    w=(L>0)!=has
    return [w0.mean(),miss0.mean()/w0.mean(),(w&miss0).sum()/miss0.sum(),(w&fa0).sum()/fa0.sum(),((L>0)&has).sum()/has.sum()]
print("policy     wrong at start | share that are misses | misses still wrong day 20 | false alarms still wrong | useful places found")
for p in ("none","random","oldest","targeted"): print(f"{p:9s}",np.round(run(p,1),3))
