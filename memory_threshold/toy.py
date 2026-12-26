"""Toy model behind docs/MEMORY_THRESHOLD.md. Run: python memory_threshold/toy.py (about a minute)"""
# Toy: a fact kept in R copies. Each step a copy is damaged w.p. p (to one of 9 wrong values). Every step the agent rewrites all copies with the majority.
# The rewrite itself goes wrong w.p. e: independently per copy (share 1-c) or the same mistake in every copy (share c).
import numpy as np
r=np.random.RandomState(0); N=4000; T=200
def life(R,p,e,c,fix=True):
    X=np.zeros((N,R),int)
    for t in range(T):
        d=r.rand(N,R)<p; X=np.where(d,r.randint(1,10,(N,R)),X)
        if fix:
            C=np.stack([(X==v).sum(1) for v in range(10)],1)+r.rand(N,10)*.5; M=C.argmax(1); X=np.repeat(M[:,None],R,1)
            b=r.rand(N,R)<e*(1-c); X=np.where(b,r.randint(1,10,(N,R)),X); s=r.rand(N)<e*c; X[s]=r.randint(1,10,s.sum())[:,None]
    C=np.stack([(X==v).sum(1) for v in range(10)],1)+r.rand(N,10)*.5; return (C.argmax(1)==0).mean()
R=(1,3,5,9,15); print('fact still right after 200 steps, copies =',R)
for e,c in((.02,0.),(.02,.25),(.02,1.)):
    print(f'repair error {e}, share made identically in every copy {c}')
    for p in(.02,.1,.2,.3,.4,.5,.6): print(f'  damage {p:.2f}',[f'{life(k,p,e,c):.2f}' for k in R])
print('no repair, 15 copies',[f'{life(15,p,0,0,False):.2f}' for p in(.02,.1)])
