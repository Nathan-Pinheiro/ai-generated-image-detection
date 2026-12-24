#include <math.h>
#include <string.h>
/* one tiny D -> 12 -> 1 tanh network trained on one image; tanh is a rational approximation (|err|<3e-3) */
#define H 12
#define BS 256
static inline void tv(float*a){for(int h=0;h<H;h++){float x=a[h]>4.97f?4.97f:(a[h]<-4.97f?-4.97f:a[h]);float q=x*x;a[h]=x*(135135.f+q*(17325.f+q*(378.f+q)))/(135135.f+q*(62370.f+q*(3150.f+q*28.f)));}}
static inline void hid(const float*x,int D,const float*W,const float*b,float*a){for(int h=0;h<H;h++)a[h]=b[h];for(int j=0;j<D;j++){float v=x[j];for(int h=0;h<H;h++)a[h]+=v*W[j*H+h];}tv(a);}
static float val(const float*X,const float*t,int n,int D,const float*W,const float*b,const float*V,float c){double s=0;float a[H];for(int i=0;i<n;i++){hid(X+i*D,D,W,b,a);float o=c;for(int h=0;h<H;h++)o+=a[h]*V[h];o-=t[i];s+=o*o;}return logf(s/n+1e-6f);}
void fit(const float*X,const float*t,int steps,int nv,int D,const float*W0,const float*V0,float*out){
 int NP=D*H+2*H+1; float P[400]={0},M[400]={0},U[400]={0},g[400]; float*W=P,*b=P+D*H,*V=b+H,*c=V+H; memcpy(W,W0,D*H*4);memcpy(V,V0,H*4);
 int ck[6]={1,3,10,30,100,300},k=0,no=0; const float*Xv=X+(long)steps*BS*D,*tt=t+(long)steps*BS; out[no++]=val(Xv,tt,nv,D,W,b,V,*c); double p1=1,p2=1;
 for(int s=0;s<steps;s++){memset(g,0,sizeof g);const float*x=X+(long)s*BS*D,*q=t+(long)s*BS;
  for(int i=0;i<BS;i++){float z[H],d[H],o=*c;hid(x+i*D,D,W,b,z);for(int h=0;h<H;h++)o+=z[h]*V[h];float e=(o-q[i])*2.f/BS;g[NP-1]+=e;
   for(int h=0;h<H;h++){d[h]=e*V[h]*(1-z[h]*z[h]);g[D*H+h]+=d[h];g[D*H+H+h]+=z[h]*e;}
   for(int j=0;j<D;j++){float v=x[i*D+j];for(int h=0;h<H;h++)g[j*H+h]+=v*d[h];}}
  p1*=.9;p2*=.99;float a1=1/(1-p1),a2=1/(1-p2);for(int i=0;i<NP;i++){M[i]=.9f*M[i]+.1f*g[i];U[i]=.99f*U[i]+.01f*g[i]*g[i];P[i]-=.01f*(M[i]*a1)/(sqrtf(U[i]*a2)+1e-6f);}
  if(k<6&&s+1==ck[k]){out[no++]=val(Xv,tt,nv,D,W,b,V,*c);k++;}}
 memcpy(out+no,P,NP*4);}
