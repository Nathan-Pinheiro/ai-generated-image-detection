# forensic features at native 224 vs project's 128 input
import cv2, numpy as np, glob, io, sys, os
from PIL import Image
from multiprocessing import Pool
cv2.setNumThreads(1)
from lib import ROOT, CACHE
R=(ROOT/"images").as_posix()
G=["adm","biggan","glide","midjourney","stable_diffusion","vqdm"]
BL=Image.Resampling.BILINEAR
# symmetry map for 5^4 co-occurrence (sign + reversal)
T=2;B=5
idx=np.arange(B**4); dg=np.stack([(idx//B**k)%B for k in range(4)],1)
enc=lambda d:(d*(B**np.arange(4))).sum(1)
canon=np.min(np.stack([enc(dg),enc(B-1-dg),enc(dg[:,::-1]),enc(B-1-dg[:,::-1])]),0)
u,CM=np.unique(canon,return_inverse=True); NC=len(u)
def cooc(r,q):
    r=np.clip(np.rint(r/q),-T,T).astype(np.int64)+T
    def one(r):
        a=r[:,:-3]+B*r[:,1:-2]+B*B*r[:,2:-1]+B**3*r[:,3:]
        b=r[:-3]+B*r[1:-2]+B*B*r[2:-1]+B**3*r[3:]
        return np.bincount(a.ravel(),minlength=B**4),np.bincount(b.ravel(),minlength=B**4)
    return one(r)
def cf(y):
    out=[]
    for name,k,q in (("o1",[-1,1],1),("o2",[1,-2,1],2),("o3",[-1,3,-3,1],3)):
        k=np.array(k,np.float32)
        h=sum(k[i]*y[:,i:y.shape[1]-len(k)+1+i] for i in range(len(k)))
        v=sum(k[i]*y[i:y.shape[0]-len(k)+1+i,:] for i in range(len(k)))
        ha,hb=cooc(h,q); va,vb=cooc(v,q)
        for c in (ha+vb,hb+va):   # along / across the filter
            m=np.bincount(CM,weights=c,minlength=NC); out.append(np.sqrt(m/m.sum()))
    return np.concatenate(out)
def spec(y,n=48):
    w=np.hanning(y.shape[0])[:,None]*np.hanning(y.shape[0])[None]
    P=np.log(np.abs(np.fft.fftshift(np.fft.fft2((y-y.mean())*w)))**2+1)
    N=y.shape[0]; c=N//2; yy,xx=np.mgrid[:N,:N]-c; r=np.hypot(yy,xx)/(N/2)
    b=np.minimum((r*n).astype(int),n); s=np.bincount(b.ravel(),P.ravel(),n+1)/np.maximum(np.bincount(b.ravel(),minlength=n+1),1)
    return s
def feats(a):
    y=a.astype(np.float32)@np.array([.299,.587,.114],np.float32)
    return np.concatenate([cf(y),spec(y)]).astype(np.float32)
def rs(a,n): return np.asarray(Image.fromarray(a).resize((n,n),BL))
def jp(a,q):
    b=io.BytesIO(); Image.fromarray(a).save(b,"JPEG",quality=q); b.seek(0); return np.asarray(Image.open(b).convert("RGB"))
def job(p):
    a=np.asarray(Image.open(p).convert("RGB")); s=rs(a,128)
    V={"n224":a,"n224_resized":rs(rs(a,112),224),"n224_jpeg":jp(a,50),
       "s128":s,"s128_resized":rs(rs(s,64),128),"s128_jpeg":jp(s,50),"c128":a[48:176,48:176]}
    return {k:feats(v) for k,v in V.items()}
if __name__=="__main__":
    P=[];M=[]
    for gi,g in enumerate(G):
        for si,s in enumerate(("train","test")):
            for li,l in enumerate(("real","fake")):
                for p in sorted(glob.glob(f"{R}/{g}/{s}/{l}/*.jpg")): P.append(p);M.append((gi,si,li))
    with Pool(4) as po: F=po.map(job,P,chunksize=20)
    np.savez(CACHE/"f.npz",meta=np.array(M),nc=NC,**{k:np.stack([f[k] for f in F]) for k in F[0]})
    print(len(P),NC,F[0]["n224"].shape)
