from lib import *
import os,time
f=np.load(CACHE/"f.npz"); M=f["meta"]; g,s,y=M.T
c=np.load(ROOT/"3-frozen-foundation-model"/"cache"/"clip_aug4.npz")
def clipv(vtr,vte):
    out=np.zeros((len(g),512),np.float32)
    for gi,n in enumerate(G):
        for si,sp in enumerate(("train","test")):
            m=(g==gi)&(s==si); out[m]=c[f"{n}|{sp}|{(vtr,vte)[si]}"]; assert (c[f"y|{n}|{sp}"]==y[m]).all()
    return out
def ev(Xtr,Xte,k,lam):   # Xte: dict variant->X
    res={}
    for tr in folds(k):
        a=np.isin(g,tr)&(s==0); m,sd=Xtr[a].mean(0),Xtr[a].std(0)+1e-6
        w=lr((Xtr[a]-m)/sd,y[a],lam)
        for v,X in Xte.items():
            for h in range(6):
                t=(g==h)&(s==1); z=sc((X[t]-m)/sd,w); res.setdefault((v,"seen" if h in tr else "unseen"),{}).setdefault(h,[]).append((auc(y[t],z),tpr5(y[t],z)))
    return res
def show(name,r):
    line=[]
    for key in r:
        L=[x for h in r[key] for x in r[key][h]]; line.append(f"{key[0]}/{key[1]} {np.mean([l[0] for l in L]):.3f}")
    print(f"{name:26s}"," | ".join(line))
    
if __name__=="__main__":
    fam={"n224":("n224_resized","n224_jpeg"),"s128":("s128_resized","s128_jpeg"),"c128":()}
    for base,ex in fam.items():
        for part,sl in (("cooc",slice(0,1014)),("spec",slice(1014,None))):
            for k in (1,3,5):
                r=ev(f[base][:,sl],{base:f[base][:,sl],**{e:f[e][:,sl] for e in ex}},k,0.03)
                show(f"{base}-{part} k={k}",r)
                if k==5: print("    per held-out:",{G[h]:round(float(r[(base,"unseen")][h][0][0]),3) for h in range(6)})
    C=clipv("original","original")
    for k in (1,3,5):
        r=ev(C,{"clip":C},k,0.03); show(f"clip k={k}",r)
        if k==5: print("    per held-out:",{G[h]:round(float(r[("clip","unseen")][h][0][0]),3) for h in range(6)})
