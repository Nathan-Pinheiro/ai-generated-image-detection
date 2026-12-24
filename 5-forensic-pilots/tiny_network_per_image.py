# One tiny network per image: predict a pixel from its 24 neighbours.
# Same initial weights and same pixel order for every image, so curves and weights are comparable.
import os, sys, time
os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["OMP_NUM_THREADS"]="1"
from features import *
from random_provenance import prov
H=12; STEPS=300; BS=256; CK=[1,3,10,30,100,300]
r0=np.random.default_rng(7); W0=r0.normal(0,1/np.sqrt(24),(24,H)).astype(np.float32); V0=r0.normal(0,1/np.sqrt(H),H).astype(np.float32)
oy,ox=[a.ravel() for a in np.mgrid[-2:3,-2:3]]; nb=(oy!=0)|(ox!=0); oy,ox=oy[nb],ox[nb]
yy=r0.integers(2,222,STEPS*BS+4000); xx=r0.integers(2,222,STEPS*BS+4000)
def fit(a):
    y=a.astype(np.float32)@np.array([.299,.587,.114],np.float32)
    N=y[yy[:,None]+oy,xx[:,None]+ox]; m=N.mean(1,keepdims=True); X=N-m; t=y[yy,xx]-m[:,0]
    sd=X.std()+1e-3; X=X/sd; t=t/sd; Xv,tv=X[-4000:],t[-4000:]
    P=[W0.copy(),np.zeros(H,np.float32),V0.copy(),np.zeros(1,np.float32)]; M=[np.zeros_like(p) for p in P]; U=[np.zeros_like(p) for p in P]
    val=lambda: np.log(((np.tanh(Xv@P[0]+P[1])@P[2]+P[3]-tv)**2).mean()+1e-6)
    L=[val()]
    for s in range(STEPS):
        x=X[s*BS:(s+1)*BS]; q=t[s*BS:(s+1)*BS]; h=np.tanh(x@P[0]+P[1]); e=(h@P[2]+P[3]-q)*2/BS
        d=np.outer(e,P[2])*(1-h*h); g=[x.T@d,d.sum(0),h.T@e,e.sum(keepdims=True)]
        for i in range(4):
            M[i]=.9*M[i]+.1*g[i]; U[i]=.99*U[i]+.01*g[i]**2; P[i]=P[i]-.01*(M[i]/(1-.9**(s+1)))/(np.sqrt(U[i]/(1-.99**(s+1)))+1e-6)
        if s+1 in CK: L.append(val())
    return np.r_[L,P[0].ravel(),P[1],P[2],P[3]].astype(np.float32)   # 7 curve values + 313 weights
def jt(t):
    i,p,mode=t; a=np.asarray(Image.open(p).convert("RGB"))
    if mode=="random": a=jp(prov(a,np.random.default_rng(10**6+i)),96)
    return fit(a)
if __name__=="__main__":
    mode=sys.argv[1]; T=[]
    for g in G:
        for s in ("train","test"):
            for l in ("real","fake"):
                for p in sorted(glob.glob(f"{R}/{g}/{s}/{l}/*.jpg")): T.append((len(T),p,mode))
    t0=time.time()
    with Pool(4) as po: F=po.map(jt,T,chunksize=20)
    np.save(CACHE/f"tiny_{mode}.npy",np.stack(F)); print("done",mode,len(F),round(time.time()-t0),"s")
