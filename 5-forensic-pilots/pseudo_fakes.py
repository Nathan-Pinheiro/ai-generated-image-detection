# pseudo-fakes made from REAL training images only (no generator involved)
from features import *
K=[cv2.INTER_NEAREST,cv2.INTER_LINEAR,cv2.INTER_CUBIC,cv2.INTER_LANCZOS4]
def pseudo(a,r):
    x=a.astype(np.float32); m=r.integers(3); n=224
    if m==0:   # resampling trace
        k=int(n*r.uniform(.4,.95)); z=cv2.resize(cv2.resize(x,(k,k),interpolation=cv2.INTER_AREA),(n,n),interpolation=K[r.integers(1,4)])
    elif m==1: # decoder-like: nearest x2 + random near-identity 3x3 conv
        z=cv2.resize(cv2.resize(x,(n//2,n//2),interpolation=cv2.INTER_AREA),(n,n),interpolation=cv2.INTER_NEAREST)
        k=np.array([[1,2,1],[2,4,2],[1,2,1]],np.float32)/16+r.normal(0,.03,(3,3)).astype(np.float32); z=cv2.filter2D(z,-1,k/k.sum())
        z=z+r.uniform(0,1.)*(z-cv2.GaussianBlur(z,(0,0),1))
    else:      # denoiser-like: edge-preserving smoothing
        z=cv2.bilateralFilter(x,5,float(r.uniform(8,40)),float(r.uniform(1,3)))
    al=r.uniform(0,.5); return np.clip(np.rint(al*x+(1-al)*z),0,255).astype(np.uint8)
def j2(t):
    i,p=t; a=np.asarray(Image.open(p).convert("RGB")); r=np.random.default_rng(i)
    return feats(jp(a,96)),feats(jp(pseudo(a,r),96)),feats(jp(pseudo(a,r),96))
if __name__=="__main__":
    P=[p for g in G for p in sorted(glob.glob(f"{R}/{g}/train/real/*.jpg"))]
    with Pool(4) as po: F=po.map(j2,list(enumerate(P)),chunksize=20)
    np.savez(CACHE/"ps.npz",real=np.stack([f[0] for f in F]),p1=np.stack([f[1] for f in F]),p2=np.stack([f[2] for f in F]))
