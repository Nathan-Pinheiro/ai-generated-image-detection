# CLIP and the tiny networks on the SAME randomly degraded images (resize 25-100 %, blur, JPEG).
# Re-creates copy "aug0" of notebook 3, so the cached CLIP features can be used. Tested on the 800
# training-split images of the held-out generator, which no model in that fold has seen.
import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"]="1"
from tiny_views import *
from PIL import ImageFilter
import lib
def augment(arr,rng):   # copied from 3-frozen-foundation-model/train_foundation.py
    im=Image.fromarray(arr)
    if rng.random()<.5: im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random()<.5:
        n_=max(32,int(128*rng.uniform(.25,1.))); im=im.resize((n_,n_),BL).resize((128,128),BL)
    if rng.random()<.5: im=im.filter(ImageFilter.GaussianBlur(rng.uniform(.1,2.)))
    if rng.random()<.8: im=Image.fromarray(jp(np.asarray(im),int(rng.integers(10,91))))
    return np.asarray(im)
def one(a):
    f=lambda k,s: view(cv2.resize(a,(s,s),interpolation=cv2.INTER_AREA) if s<128 else a,k,s)
    return np.concatenate([f("g",128),f("g",80),f("c",80)])
def view(z,kind,size):
    z=z.astype(np.float32); yy=(2+UY*(size-4)).astype(int); xx=(2+UX*(size-4)).astype(int)
    if kind=="g":
        q=z@np.array([.299,.587,.114],np.float32); N=q[yy[:,None]+oy,xx[:,None]+ox]; m=N.mean(1,keepdims=True); return run(N-m,q[yy,xx]-m[:,0])
    N=z[yy[:,None]+cy,xx[:,None]+cx]; N=N-N.mean(1,keepdims=True); return run(np.concatenate([N[:,:,0],N[:,:,2]],1),N[:,4,1])
if __name__=="__main__":
    out=CACHE/"tiny_aug0.npy"
    if not out.exists():
        D=[]
        for gi,g_ in enumerate(G):
            rng=np.random.default_rng(1000*gi)
            for l in ("real","fake"):
                for p in sorted(glob.glob(f"{R}/{g_}/train/{l}/*.jpg")): D.append(augment(np.asarray(Image.open(p).convert("RGB").resize((128,128),BL)),rng))
        with Pool(4) as po: np.save(out,np.stack(po.map(one,D,chunksize=10)))
    T=np.load(out); c=np.load(lib.ROOT/"3-frozen-foundation-model"/"cache"/"clip_aug4.npz")
    K=["original"]+[f"aug{i}" for i in range(4)]; C={k:np.concatenate([c[f"{n_}|train|{k}"] for n_ in G]) for k in K}
    g=np.repeat(range(6),800); y=np.tile(np.r_[np.zeros(400),np.ones(400)],6).astype(int)
    def fit(Xs,m,lam):
        X=np.concatenate([x[m] for x in Xs]); Y=np.tile(y[m],len(Xs)); mu,sd=X.mean(0),X.std(0)+1e-6; w=lib.lr((X-mu)/sd,Y,lam,it=8); return lambda Z:lib.sc((Z-mu)/sd,w)
    B=np.random.default_rng(0)
    for k in (1,5):
        A={n_:[] for n_ in ("CLIP trained on originals","CLIP trained on damaged copies","tiny","CLIP damaged + tiny")}; dl=[]
        for tr in lib.folds(k):
            m=np.isin(g,tr); r=m&(y==0); t0_=C["aug0"]
            sc_=lambda f,Z:(f(Z)-f(Z[r]).mean())/f(Z[r]).std()
            s0=sc_(fit([C["original"]],m,.03),t0_); s1=sc_(fit([C[k_] for k_ in K],m,.03),t0_); s2=sc_(fit([T],m,.03),T)
            for h in range(6):
                if h in tr: continue
                t=g==h
                for n_,v in zip(A,(s0,s1,s2,s1+s2)): A[n_].append(lib.auc(y[t],v[t]))
                if k==5: dl.append((s1[t],s2[t]))
        print("k =",k); [print(f"  {n_:32s}{np.mean(v):.3f}",np.round(v,2) if k==5 else "") for n_,v in A.items()]
    d=[]
    for b in range(300):
        i=np.r_[B.integers(0,400,400),B.integers(400,800,400)]; yy=np.r_[np.zeros(400),np.ones(400)].astype(int); d.append(np.mean([lib.auc(yy,(a+b_)[i])-lib.auc(yy,a[i]) for a,b_ in dl]))
    print("gain from tiny over CLIP, k=5: %.3f [%.3f, %.3f]"%(np.mean(d),*np.quantile(d,[.025,.975])))
