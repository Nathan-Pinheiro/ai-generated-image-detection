from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent; CACHE=Path(__file__).resolve().parent/"cache"; CACHE.mkdir(exist_ok=True)
import numpy as np
G=["adm","biggan","glide","midjourney","stable_diffusion","vqdm"]
def auc(y,s):
    o=np.argsort(s,kind="mergesort"); r=np.empty(len(s)); r[o]=np.arange(1,len(s)+1)
    # ties
    ss=s[o]; i=0
    u,inv,c=np.unique(s,return_inverse=True,return_counts=True); cs=np.cumsum(c); r=(cs-(c-1)/2)[inv]
    n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def tpr5(y,s):
    t=np.quantile(s[y==0],.95); return (s[y==1]>t).mean()
def std(tr,*o):
    m,s=tr.mean(0),tr.std(0)+1e-6; return [(x-m)/s for x in (tr,)+o]
def lr(X,y,lam,it=12,w0=None):
    # L2 logistic by IRLS; lam in per-sample units
    n,d=X.shape; X1=np.c_[X,np.ones(n)].astype(np.float64); w=np.zeros(d+1); R=np.eye(d+1)*lam*n; R[-1,-1]=1e-6
    for _ in range(it):
        p=1/(1+np.exp(-np.clip(X1@w,-30,30))); W=np.maximum(p*(1-p),1e-5)
        g=X1.T@(p-y)+R@w; H=(X1*W[:,None]).T@X1+R; st=np.linalg.solve(H,g); w-=st
        if np.abs(st).max()<1e-4: break
    return w
def sc(X,w): return X@w[:-1]+w[-1]
def folds(k):
    if k==1: return [[i] for i in range(6)]
    if k==5: return [[j for j in range(6) if j!=h] for h in range(6)]
    return [[(i+j)%6 for j in range(3)] for i in range(6)]
