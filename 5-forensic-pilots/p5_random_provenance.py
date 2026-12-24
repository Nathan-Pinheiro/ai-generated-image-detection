from p1_forensic_features import *
P=np.load(CACHE/"pv.npz"); X=P["x"]; PP=P["p"]; te=s==1; N=f["n224"]; S=slice(1014,None); Q=slice(0,1014)
C=clipv("original","original"); rng=np.random.default_rng(0)
def go(fn,k=5):
    A=np.full(6,np.nan)
    for tr in folds(5):
        h=[i for i in range(6) if i not in tr][0]; t=te&(g==h); A[h]=auc(y[t],fn(tr,t))
    return "%.3f "%A.mean()+str(np.round(A,2))
def sup(Xa,Xb,sl):
    def fn(tr,t):
        a=np.isin(g,tr)&(s==0); m,sd=Xa[a][:,sl].mean(0),Xa[a][:,sl].std(0)+1e-6; w=lr((Xa[a][:,sl]-m)/sd,y[a],.03); return sc((Xb[t][:,sl]-m)/sd,w)
    return fn
print("RANDOMISED PROVENANCE (test = random resize history for every image), k=5 unseen")
print("spec  trained on originals ",go(sup(N,X,S))); print("spec  trained randomised   ",go(sup(X,X,S)))
print("cooc  trained on originals ",go(sup(N,X,Q))); print("cooc  trained randomised   ",go(sup(X,X,Q)))
gr=np.repeat(range(6),400)
def ps_(sl):
    def fn(tr,t):
        a=np.isin(g,tr)&(s==0)&(y==0); q=np.isin(gr,tr); Z=np.r_[X[a],PP[q]][:,sl]; Y=np.r_[np.zeros(a.sum()),np.ones(q.sum())]; m,sd=Z.mean(0),Z.std(0)+1e-6
        return sc((X[t][:,sl]-m)/sd,lr((Z-m)/sd,Y,.03))
    return fn
print("pseudo-fake spec (real-only)",go(ps_(S))); print("pseudo-fake cooc (real-only)",go(ps_(Q)))
def mh(tr,t):
    r=np.isin(g,tr)&(s==0)&(y==0); m,sd=X[r][:,Q].mean(0),X[r][:,Q].std(0)+1e-6; z=(X[r][:,Q]-m)/sd; cv=np.cov(z.T); cv=.9*cv+.1*np.eye(len(cv)); v=(X[t][:,Q]-m)/sd; return np.einsum("ij,ij->i",v@np.linalg.inv(cv),v)
print("maha cooc (real-only)       ",go(mh))
print("CLIP-feature training tricks (original images), k=5 unseen / k=1 unseen")
def lin(tr,mode):
    a=np.isin(g,tr)&(s==0); m,sd=C[a].mean(0),C[a].std(0)+1e-6; Z=(C-m)/sd; r=np.flatnonzero(a&(y==0)); q=np.flatnonzero(a&(y==1))
    if mode=="plain": return m,sd,[lr(Z[a],y[a],.03)]
    if mode=="LBR":
        al=rng.uniform(.5,.8,(len(q)*2,1)); q2=np.r_[q,q]; B=al*Z[rng.choice(r,len(q2))]+(1-al)*Z[q2]; return m,sd,[lr(np.r_[Z[r],B],np.r_[np.zeros(len(r)),np.ones(len(B))],.03)]
    if mode=="per-gen heads": return m,sd,[lr(Z[np.r_[r,q[g[q]==i]]],np.r_[np.zeros(len(r)),np.ones((g[q]==i).sum())],.03) for i in tr]
for mode in ("plain","LBR","per-gen heads"):
    for k in (5,1) if mode!="per-gen heads" else (5,):
        A=[];Mx=[];F=[]
        for tr in folds(k):
            m,sd,W=lin(tr,mode)
            for h in range(6):
                if h in tr: continue
                t=te&(g==h); V=np.stack([sc((C[t]-m)/sd,w) for w in W]); A.append(auc(y[t],V.mean(0))); Mx.append(auc(y[t],V.max(0))); F.append((V.mean(0)[y[t]==1]>0).mean())
        print(f"{mode} k={k}: mean {np.mean(A):.3f} max {np.mean(Mx):.3f} fake recall@0 {np.mean(F):.2f}")
print("lambda sensitivity clip k=5:",[ (l,go(lambda tr,t,l=l:(lambda a:(lambda m,sd: sc((C[t]-m)/sd,lr((C[a]-m)/sd,y[a],l)))(C[a].mean(0),C[a].std(0)+1e-6))(np.isin(g,tr)&(s==0)))[:5]) for l in (.003,.03,.3,1)])
