from p1_forensic_features import *
ps=np.load(CACHE/"ps.npz"); N=f["n224"]; S=N[:,1014:]; Q=N[:,:1014]; te=s==1
C=clipv("original","original"); Cr=clipv("resized","resized")
def z(X,a): m,sd=X[a].mean(0),X[a].std(0)+1e-6; return (X-m)/sd,m,sd
print("== resizing REAL photos: false-positive rate at 0.5 (k=5)")
for nm,X,Xr in (("clip_plain",C,Cr),("spec224",S,f["n224_resized"][:,1014:])):
    a0=[];a1=[];b0=[];b1=[]
    for tr in folds(5):
        a=np.isin(g,tr)&(s==0); Z,m,sd=z(X,a); w=lr(Z[a],y[a],.03); Zr=(Xr-m)/sd
        for h in range(6):
            r=te&(y==0)&(g==h); k=te&(y==1)&(g==h)
            a0.append((sc(Z[r],w)>0).mean()); a1.append((sc(Zr[r],w)>0).mean()); b0.append((sc(Z[k],w)>0).mean()); b1.append((sc(Zr[k],w)>0).mean())
    print(nm,"reals called fake: orig %.2f -> resized %.2f | fakes called fake: %.2f -> %.2f"%tuple(map(np.mean,(a0,a1,b0,b1))))
# ---- score tables for fusion, k=5 (and 1,3)
def scores(k):
    out=[]
    pX=np.r_[ps["real"],ps["p1"],ps["p2"]][:,1014:]; py=np.r_[np.zeros(2400),np.ones(4800)]; pg=np.r_[np.repeat(range(6),400),np.repeat(range(6),400),np.repeat(range(6),400)]
    for tr in folds(k):
        a=np.isin(g,tr)&(s==0); d={}
        for nm,X in (("clip",C),("spec",S),("cooc",Q)):
            Z,_,_=z(X,a); d[nm]=sc(Z,lr(Z[a],y[a],.03))
        q=np.isin(pg,tr); m,sd=pX[q].mean(0),pX[q].std(0)+1e-6; d["pseudo_spec"]=sc((S-m)/sd,lr((pX[q]-m)/sd,py[q],.03))
        r=a&(y==0); m,sd=Q[r].mean(0),Q[r].std(0)+1e-6; zz=(Q-m)/sd; cv=np.cov(zz[r].T); cv=.9*cv+.1*np.eye(len(cv)); d["maha_cooc"]=np.log(np.einsum("ij,ij->i",zz@np.linalg.inv(cv),zz))
        for n in d: mu,sg=d[n][r].mean(),d[n][r].std(); d[n]=(d[n]-mu)/sg     # standardise on REAL train scores only
        out.append((tr,d))
    return out
combos={"clip":["clip"],"spec":["spec"],"cooc":["cooc"],"pseudo_spec":["pseudo_spec"],"maha_cooc":["maha_cooc"],"clip+spec":["clip","spec"],"clip+pseudo":["clip","pseudo_spec"],"clip+maha":["clip","maha_cooc"],"clip+pseudo+maha":["clip","pseudo_spec","maha_cooc"],"pseudo+maha (no fakes)":["pseudo_spec","maha_cooc"],"all5":["clip","spec","cooc","pseudo_spec","maha_cooc"]}
for k in (1,3,5):
    sk=scores(k); print(f"== fusion k={k}: unseen AUC | TPR5 | seen AUC")
    for n,cs in combos.items():
        U=[];T5=[];E=[];ph={}
        for tr,d in sk:
            v=sum(d[c_] for c_ in cs)
            for h in range(6):
                t=te&(g==h); q=auc(y[t],v[t])
                if h in tr: E.append(q)
                else: U.append(q); T5.append(tpr5(y[t],v[t])); ph.setdefault(h,[]).append(q)
        print(f"{n:24s}{np.mean(U):.3f} | {np.mean(T5):.3f} | {np.mean(E):.3f}  ",[round(float(np.mean(ph[h])),2) for h in range(6)])
    if k==5: import pickle; pickle.dump(sk,open(CACHE/"sk5.pkl","wb"))
