from p1_forensic_features import *
ps=np.load(CACHE/"ps.npz"); C=clipv("original","original"); N=f["n224"]; S=N[:,1014:]; Q=N[:,:1014]
te=s==1
print("== NULL: real(gen A) vs real(gen B), should be .5")
for nm,X in (("spec",S),("cooc",Q),("clip",C)):
    A=[]
    for i in range(6):
        for j in range(i+1,6):
            a=(y==0)&(s==0)&np.isin(g,[i,j]); t=(y==0)&te&np.isin(g,[i,j]); m,sd=X[a].mean(0),X[a].std(0)+1e-6
            w=lr((X[a]-m)/sd,(g[a]==j)*1.,.03); A.append(auc((g[t]==j)*1,sc((X[t]-m)/sd,w)))
    print(nm,"mean %.3f min %.3f max %.3f"%(np.mean(A),min(A),max(A)))
print("== mean log-spectrum gap fake-real by band (0..1 Nyquist, 6 bands)")
for h in range(6):
    d=S[(g==h)&(y==1)].mean(0)-S[(g==h)&(y==0)].mean(0); print(f"{G[h]:17s}",np.round([d[i:i+8].mean() for i in range(0,48,8)],2))
print("== spectrum only, honest control: train AND test after 224->112->224 (removes >0.5 Nyquist)")
Z=f["n224_resized"]
for nm,sl in (("spec",slice(1014,None)),("cooc",slice(0,1014))):
    r=ev(Z[:,sl],{"rr":Z[:,sl]},5,.03); show(nm,r); print("   ",{G[h]:round(float(r[("rr","unseen")][h][0][0]),3) for h in range(6)})
print("== REAL-ONLY: real vs self-made pseudo-fakes, zero generated images in training")
for nm,sl in (("spec",slice(1014,None)),("cooc",slice(0,1014)),("both",slice(None))):
    X=np.r_[ps["real"],ps["p1"],ps["p2"]][:,sl]; yy=np.r_[np.zeros(2400),np.ones(4800)]; m,sd=X.mean(0),X.std(0)+1e-6
    w=lr((X-m)/sd,yy,.03); z=sc((N[:,sl]-m)/sd,w); a=[auc(y[te&(g==h)],z[te&(g==h)]) for h in range(6)]
    print(nm,"mean %.3f"%np.mean(a),{G[h]:round(float(a[h]),3) for h in range(6)})
print("== REAL-ONLY Mahalanobis on forensic features (pooled 2400 reals)")
for nm,X in (("spec",S),("cooc",Q)):
    a=(s==0)&(y==0); m,sd=X[a].mean(0),X[a].std(0)+1e-6; z=(X-m)/sd; cv=np.cov(z[a].T); cv=.9*cv+.1*np.eye(len(cv)); d=np.einsum("ij,ij->i",z@np.linalg.inv(cv),z)
    q=[auc(y[te&(g==h)],d[te&(g==h)]) for h in range(6)]; print(nm,"mean %.3f"%np.mean(q),np.round(q,3))
