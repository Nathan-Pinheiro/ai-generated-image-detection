from lib import *
g=np.repeat(range(6),1100); s=np.tile(np.r_[np.zeros(800),np.ones(300)],6).astype(int); y=np.tile(np.r_[np.zeros(400),np.ones(400),np.zeros(150),np.ones(150)],6).astype(int); te=s==1
O=np.load(CACHE/"tiny_original.npy"); Rn=np.load(CACHE/"tiny_random.npy")
c=np.load(ROOT/"3-frozen-foundation-model"/"cache"/"clip_aug4.npz")
C=np.concatenate([c[f"{n}|{sp}|original"] for n in G for sp in ("train","test")]); assert (np.concatenate([c[f"y|{n}|{sp}"] for n in G for sp in ("train","test")])==y).all()
def z(X,a): m,sd=X[a].mean(0),X[a].std(0)+1e-6; return (X-m)/sd
def sup(Xa,Xb):
    def fn(tr):
        a=np.isin(g,tr)&(s==0); m,sd=Xa[a].mean(0),Xa[a].std(0)+1e-6; w=lr((Xa[a]-m)/sd,y[a],.03); v=sc((Xb-m)/sd,w); r=sc((Xa[a&(y==0)]-m)/sd,w); return (v-r.mean())/r.std()
    return fn
def maha(X):
    def fn(tr):
        r=np.isin(g,tr)&(s==0)&(y==0); Z=z(X,r); cv=np.cov(Z[r].T); cv=.9*cv+.1*np.eye(len(cv)); d=np.log(np.einsum("ij,ij->i",Z@np.linalg.inv(cv),Z)); return (d-d[r].mean())/d[r].std()
    return fn
def show(nm,fn,ks=(1,3,5)):
    o=[]
    for k in ks:
        U={h:[] for h in range(6)};E=[]
        for tr in folds(k):
            v=fn(tr)
            for h in range(6):
                t=te&(g==h); q=auc(y[t],v[t]); (E if h in tr else U[h]).append(q)
        o.append("k=%d unseen %.3f seen %.3f"%(k,np.mean(sum(U.values(),[])),np.mean(E)))
    print(f"{nm:34s}"," | ".join(o),[round(float(np.mean(U[h])),2) for h in range(6)],flush=True)
print("mean learning curve, log error at steps 0,1,3,10,30,100,300"); print("real",np.round(O[y==0,:7].mean(0),2))
for h in range(6): print(f"{G[h]:17s}",np.round(O[(g==h)&(y==1),:7].mean(0)-O[(g==h)&(y==0),:7].mean(0),2))
cu,w=slice(0,7),slice(7,None)
print("ORIGINAL IMAGES"); show("learning curve only (7 numbers)",sup(O[:,cu],O[:,cu])); show("weights only",sup(O[:,w],O[:,w])); show("curve+weights",sup(O,O)); show("weights, real-only distance",maha(O[:,w])); show("curve, real-only distance",maha(O[:,cu]))
cl=sup(C,C); a_=sup(O,O); b_=maha(O[:,w]); show("CLIP",cl); show("CLIP + tiny",lambda tr:cl(tr)+a_(tr)); show("CLIP + tiny real-only",lambda tr:cl(tr)+b_(tr))
print("RANDOM RESIZE HISTORY (train and test)"); show("learning curve only",sup(Rn[:,cu],Rn[:,cu])); show("curve+weights",sup(Rn,Rn)); show("weights, real-only distance",maha(Rn[:,w]))
r=te&(y==0); print("trained on originals, reals called fake: original %.2f, random resize %.2f"%tuple(np.mean([[(X_:=sup(O,Xb)(tr))[r].__gt__(np.quantile(sup(O,O)(tr)[r],.8)).mean() for Xb in (O,Rn)] for tr in folds(5)],0)))
