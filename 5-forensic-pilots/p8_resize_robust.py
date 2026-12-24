from lib import *
g=np.repeat(range(6),1100); s=np.tile(np.r_[np.zeros(800),np.ones(300)],6).astype(int); y=np.tile(np.r_[np.zeros(400),np.ones(400),np.zeros(150),np.ones(150)],6).astype(int); te=s==1; tr_=np.flatnonzero(s==0)
ld=lambda k: np.concatenate([np.load(CACHE/f"views_{k}_{p}.npy") for p in range(3)])
O,V0=ld(-1),ld(0); A={1:ld(1),2:ld(2)}                      # A: training images only, other random histories
names=["g224","g112","g80","c224","c112","c80"]; st=np.cumsum([0,320,320,320,248,248,248]); 
def col(vs,curve=False): return np.concatenate([np.arange(st[names.index(v)],st[names.index(v)]+(7 if curve else st[names.index(v)+1]-st[names.index(v)])) for v in vs])
def ev(c,naug,lam=.03,ks=(1,5),orig_in=False):
    out=[]
    for k in ks:
        R_={"rand":{h:[] for h in range(6)},"orig":{h:[] for h in range(6)}};sn=[];fp=[]
        for tr in folds(k):
            m0=np.isin(g[tr_],tr); X=[V0[tr_][m0][:,c]]+[A[a][m0][:,c] for a in range(1,naug)]+([O[tr_][m0][:,c]] if orig_in else []); Y=np.tile(y[tr_][m0],len(X)); X=np.concatenate(X)
            m,sd=X.mean(0),X.std(0)+1e-6; w=lr((X-m)/sd,Y,lam,it=8); vr,vo=sc((V0[te][:,c]-m)/sd,w),sc((O[te][:,c]-m)/sd,w)
            for h in range(6):
                t=g[te]==h; yy=y[te][t]
                if h in tr: sn.append(auc(yy,vr[t]))
                else: R_["rand"][h].append(auc(yy,vr[t])); R_["orig"][h].append(auc(yy,vo[t]))
            r=y[te]==0; q=np.quantile(vo[r],.8); fp.append((vr[r]>q).mean())
        out.append((np.mean(sum(R_["rand"].values(),[])),np.mean(sum(R_["orig"].values(),[])),np.mean(sn),np.mean(fp),[round(float(np.mean(R_["rand"][h])),2) for h in range(6)]))
    return out
def show(n,*a,**k):
    o=ev(*a,**k); print(f"{n:42s} k=1 {o[0][0]:.3f} | k=5 {o[-1][0]:.3f} (seen {o[-1][2]:.3f}, orig imgs {o[-1][1]:.3f}, real FPR .20->{o[-1][3]:.2f})",o[-1][4],flush=True)
if __name__=="__main__":
    print("AUC on unseen generators when EVERY test image has a random resize history")
    for v in names: show(v+" curve",col([v],True),1); show(v+" curve+weights",col([v]),1)
    gs,cs=names[:3],names[3:]
    show("grey 3 sizes",col(gs),1); show("colour 3 sizes",col(cs),1); show("all, curves only",col(names,True),1); show("all",col(names),1,lam=.1)
    show("all, curves, 3 histories",col(names,True),3); show("colour 3 sizes, 3 histories",col(cs),3)
    show("all, 3 histories",col(names),3,lam=.1,ks=(5,))
