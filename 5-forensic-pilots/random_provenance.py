from features import *
from pseudo_fakes import K
def prov(a,r):   # random resize history, same law for real and fake
    k=int(224*r.uniform(.35,1.0)); x=cv2.resize(cv2.resize(a,(k,k),interpolation=cv2.INTER_AREA),(224,224),interpolation=K[r.integers(1,4)]); return x
def dec(a,r):    # pseudo-fake without the plain-resample recipe
    x=a.astype(np.float32)
    if r.random()<.5:
        z=cv2.resize(cv2.resize(x,(112,112),interpolation=cv2.INTER_AREA),(224,224),interpolation=cv2.INTER_NEAREST)
        k=np.array([[1,2,1],[2,4,2],[1,2,1]],np.float32)/16+r.normal(0,.03,(3,3)).astype(np.float32); z=cv2.filter2D(z,-1,k/k.sum()); z=z+r.uniform(0,1.)*(z-cv2.GaussianBlur(z,(0,0),1))
    else: z=cv2.bilateralFilter(x,5,float(r.uniform(8,40)),float(r.uniform(1,3)))
    al=r.uniform(0,.5); return np.clip(np.rint(al*x+(1-al)*z),0,255).astype(np.uint8)
def j3(t):
    i,p,ps=t; a=np.asarray(Image.open(p).convert("RGB")); r=np.random.default_rng(10**6+i)
    return feats(jp(prov(a,r),96)), (feats(jp(prov(dec(a,r),r),96)) if ps else None)
if __name__=="__main__":
    T=[]
    for g in G:
        for s in ("train","test"):
            for l in ("real","fake"):
                for p in sorted(glob.glob(f"{R}/{g}/{s}/{l}/*.jpg")): T.append((len(T),p,s=="train" and l=="real"))
    with Pool(4) as po: F=po.map(j3,T,chunksize=20)
    np.savez(CACHE/"pv.npz",x=np.stack([f[0] for f in F]),p=np.stack([f[1] for f in F if f[1] is not None]))
