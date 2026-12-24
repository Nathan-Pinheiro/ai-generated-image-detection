# tiny network per image, several "views": grey or colour prediction, at several common image sizes
import os, sys, time, ctypes
os.environ["OPENBLAS_NUM_THREADS"]="1"
from features import *
from random_provenance import prov
L=ctypes.CDLL(os.path.abspath("tiny.so")); fp=np.ctypeslib.ndpointer(np.float32,flags="C"); L.fit.argtypes=[fp,fp,ctypes.c_int,ctypes.c_int,ctypes.c_int,fp,fp,fp]
H=12;STEPS=300;BS=256;NV=4000;n=STEPS*BS+NV
r0=np.random.default_rng(7); W0=r0.normal(0,1/np.sqrt(24),(24,H)).astype(np.float32); V0=r0.normal(0,1/np.sqrt(H),H).astype(np.float32)
oy,ox=[a.ravel() for a in np.mgrid[-2:3,-2:3]]; nb=(oy!=0)|(ox!=0); oy,ox=oy[nb],ox[nb]; cy,cx=[a.ravel() for a in np.mgrid[-1:2,-1:2]]
UY,UX=r0.random(n),r0.random(n)
VIEWS=[("g",224),("g",112),("g",80),("c",224),("c",112),("c",80)]
def run(X,t):
    X=X.astype(np.float32);t=t.astype(np.float32); D=X.shape[1]; sd=X.std()+1e-3; o=np.empty(7+D*H+2*H+1,np.float32); L.fit(np.ascontiguousarray(X/sd),np.ascontiguousarray(t/sd),STEPS,NV,D,np.ascontiguousarray(W0[:D]),V0,o); return o
def view(a,kind,size):
    z=(cv2.resize(a,(size,size),interpolation=cv2.INTER_AREA) if size<224 else a).astype(np.float32)
    yy=(2+UY*(size-4)).astype(int); xx=(2+UX*(size-4)).astype(int)
    if kind=="g":
        y=z@np.array([.299,.587,.114],np.float32); N=y[yy[:,None]+oy,xx[:,None]+ox]; m=N.mean(1,keepdims=True); return run(N-m,y[yy,xx]-m[:,0])
    N=z[yy[:,None]+cy,xx[:,None]+cx]; N=N-N.mean(1,keepdims=True)     # green detail from red+blue detail
    return run(np.concatenate([N[:,:,0],N[:,:,2]],1),N[:,4,1])
def jv(t):
    i,p,seed=t; a=np.asarray(Image.open(p).convert("RGB"))
    if seed>=0: a=jp(prov(a,np.random.default_rng(10**6*(seed+1)+i)),96)
    return np.concatenate([view(a,k,s) for k,s in VIEWS])
if __name__=="__main__":
    seed,part=int(sys.argv[1]),int(sys.argv[2]); only=len(sys.argv)>3; T=[]; i=0     # seed -1 = original images; part 0-2; extra arg = training images only
    for g in G:
        for s in ("train","test"):
            for l in ("real","fake"):
                for p in sorted(glob.glob(f"{R}/{g}/{s}/{l}/*.jpg")):
                    if not only or s=="train": T.append((i,p,seed))
                    i+=1
    T=T[part*len(T)//3:(part+1)*len(T)//3]; t0=time.time()
    with Pool(4) as po: F=po.map(jv,T,chunksize=10)
    np.save(CACHE/f"views_{seed}_{part}.npy",np.stack(F)); print("done",seed,len(F),F[0].shape,round(time.time()-t0),"s",flush=True)
