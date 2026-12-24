from p1_forensic_features import *
C=clipv("original","original"); te=s==1; rng=np.random.default_rng(0)
print("generator count vs data size, CLIP head, unseen AUC (5 random subsets)")
for k in (1,3,5):
    for tot in (800,2400,4000):
        n=tot//(2*k)
        if n>400: continue
        A=[]
        for rep in range(5 if n<400 else 1):
            for tr in folds(k):
                ii=np.concatenate([rng.choice(np.flatnonzero((g==i)&(s==0)&(y==l)),n,replace=False) for i in tr for l in (0,1)]); m,sd=C[ii].mean(0),C[ii].std(0)+1e-6; w=lr((C[ii]-m)/sd,y[ii],.03,it=8)
                A+=[auc(y[te&(g==h)],sc((C[te&(g==h)]-m)/sd,w)) for h in range(6) if h not in tr]
        print(f"k={k} total={tot} ({n}/class/gen): {np.mean(A):.3f}")
