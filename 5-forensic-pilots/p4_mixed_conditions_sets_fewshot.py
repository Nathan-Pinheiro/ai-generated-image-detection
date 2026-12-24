from p1_forensic_features import *
import pickle
ps=np.load(CACHE/"ps.npz"); N=f["n224"]; S=N[:,1014:]; Q=N[:,:1014]; te=s==1
C=clipv("original","original"); Cr=clipv("resized","resized"); Cj=clipv("original","jpeg"); Sr=f["n224_resized"][:,1014:]
rng=np.random.default_rng(0)
def nz(X,a): m,sd=X[a].mean(0),X[a].std(0)+1e-6; return m,sd
print("== condition-mixed test (half of ALL images resized, same rate in real and fake); k=5 unseen")
half=rng.random(len(g))<.5
for nm in ("plain","mixed","resized-only"):
    res=[]
    for tr in folds(5):
        h=[i for i in range(6) if i not in tr][0]; a=np.isin(g,tr)&(s==0)
        X={"plain":C[a],"mixed":np.r_[C[a],Cr[a]],"resized-only":Cr[a]}[nm]; Y=np.r_[y[a],y[a]] if nm=="mixed" else y[a]
        m,sd=X.mean(0),X.std(0)+1e-6; w=lr((X-m)/sd,Y,.03); t=te&(g==h); zo=sc((C[t]-m)/sd,w); zr=sc((Cr[t]-m)/sd,w); hh=half[t]
        r0=y[t]==0
        res.append((auc(y[t],zo),auc(y[t],zr),auc(y[t],np.where(hh,zr,zo)),(zo[r0]>0).mean(),(zr[r0]>0).mean()))
    print("clip_%s orig %.3f | resized %.3f | mixed-conditions %.3f | FPR orig %.2f resized %.2f"%((nm,)+tuple(np.mean(res,0))))
sk=pickle.load(open(CACHE/"sk5.pkl","rb"))
print("== paired bootstrap, held-out mean AUC k=5")
B={k:[] for k in ("clip","clip+pseudo","clip+pseudo+maha","pseudo+maha","d1","d2")}
idx={h:np.flatnonzero(te&(g==h)) for h in range(6)}
for b in range(300):
    o={k:[] for k in ("clip","clip+pseudo","clip+pseudo+maha","pseudo+maha")}
    for tr,d in sk:
        h=[i for i in range(6) if i not in tr][0]; t=idx[h]; r=t[y[t]==0]; q=t[y[t]==1]; t=np.r_[rng.choice(r,150),rng.choice(q,150)]
        for k in o: o[k].append(auc(y[t],sum(d[{"clip":"clip","pseudo":"pseudo_spec","maha":"maha_cooc"}[c_]][t] for c_ in k.split("+"))))
    for k in o: B[k].append(np.mean(o[k]))
    B["d1"].append(B["clip+pseudo+maha"][-1]-B["clip"][-1]); B["d2"].append(B["pseudo+maha"][-1]-B["clip"][-1])
for k in B: print(f"{k:20s} {np.mean(B[k]):.3f} [{np.quantile(B[k],.025):.3f},{np.quantile(B[k],.975):.3f}]")
print("== set-level detection: n images from one unknown source, k=5 held-out")
for nm,cs in (("clip",["clip"]),("clip+pseudo+maha",["clip","pseudo_spec","maha_cooc"])):
    for n in (1,5,10,25):
        A=[]
        for tr,d in sk:
            h=[i for i in range(6) if i not in tr][0]; v=sum(d[c_] for c_ in cs); r=idx[h][y[idx[h]]==0]; q=idx[h][y[idx[h]]==1]
            a0=[v[rng.choice(r,n,replace=False)].mean() for _ in range(300)]; a1=[v[rng.choice(q,n,replace=False)].mean() for _ in range(300)]
            A.append(auc(np.r_[np.zeros(300),np.ones(300)],np.r_[a0,a1]))
        print(nm,"n=%d mean %.3f"%(n,np.mean(A)),np.round(A,2))
print("== few-shot: add n labelled fakes of the NEW generator (weighted), clip head; k=5")
for n in (0,5,10,20,50,100,400):
    A=[]
    for tr in folds(5):
        h=[i for i in range(6) if i not in tr][0]; a=np.flatnonzero(np.isin(g,tr)&(s==0)); m,sd=nz(C,a); Z=(C-m)/sd; new=np.flatnonzero((g==h)&(s==0)&(y==1)); t=te&(g==h)
        for rep in range(1 if n in(0,400) else 4):
            if n==0: ii=a
            else: ii=np.r_[a,np.repeat(rng.choice(new,n,replace=False),max(1,400//n))]
            A.append(auc(y[t],sc(Z[t],lr(Z[ii],y[ii],.03,it=8))))
    print("n=%d unseen AUC %.3f"%(n,np.mean(A)))
