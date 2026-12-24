"""Simulation added after the forecast tests: how large a gain should the twin-close filter show, and how often can 80 days detect it?"""
import numpy as np, sys
from concurrent.futures import ProcessPoolExecutor
def one(a):
    seed,mult=a; g=np.random.default_rng(seed); N,T0,T1=193,420,85; T=T0+T1; l=.94
    # GARCH(1,1) fundamentals with t(5) shocks; bursty common noise intensity (lognormal), shares as estimated for regime B
    h=np.ones(N); xi=np.empty((T,N)); s=np.empty((T,N)); z=g.standard_t(5,(T,N))/np.sqrt(5/3)
    for t in range(T): s[t]=h; xi[t]=np.sqrt(h)*z[t]; h=.05+.08*xi[t]**2+.87*h
    wN,wB,c=.100*mult,.068*mult,.066*mult; k=np.exp(g.normal(0,.9,T)); k/=np.exp(.405); k[:T0]=0
    cc=min(c,.98*min(wN,wB)); f=np.sqrt(k)[:,None]
    com=g.normal(0,1,(T,N))*np.sqrt(cc); u=f*(com+g.normal(0,1,(T,N))*np.sqrt(wN-cc)); v=f*(com+g.normal(0,1,(T,N))*np.sqrt(wB-cc))
    r=xi+u-np.vstack([np.zeros(N),u[:-1]]); G=u-v; om_a=(wB-cc)/max(wN+wB-2*cc,1e-9) if mult else 1.; om=om_a**2*wN+(1-om_a)**2*wB+2*om_a*(1-om_a)*cc
    def run(twin):
        s2=np.ones(N); d=np.zeros(N); P=np.zeros(N); M=np.zeros((T,N)); V=np.empty((T,N))
        for t in range(T):
            on=twin and t>=T0; aa=om_a if on else 1.; w=om if on else 0.; e=r[t]-(1-aa)*G[t]*on-d; Pp=P+s2; Vv=Pp+w*s2; K=Pp/Vv; d=d+K*e-r[t]; d=d if on else np.zeros(N); P=Pp*(1-K); s2=l*s2+(1-l)*s2*e*e/Vv; M[t]=d; V[t]=P+5*s2+(wN*s2 if on else 0)
        return M,V
    y=np.array([r[t+1:t+6].sum(0) if t+5<T else np.full(N,np.nan) for t in range(T)]); L=[]
    y1=np.vstack([r[1:],np.full(N,np.nan)])
    for tw in(True,False):
        M,V=run(tw); sd=np.sqrt(V); q=np.quantile(((y-M)/sd)[120:T0-6],.01); x=M+sd*q; L.append(np.mean((.01-(y<x))*(y-x),1)[T0+16:T-5]); 
        if tw: R=1-((y1-M)[T0+16:T-1]**2).sum()/(y1[T0+16:T-1]**2).sum()
    d=L[0]-L[1]; n=len(d); kk=int(np.ceil(n/10)); ix=((g.integers(0,n,(1000,kk))[:,:,None]+np.arange(10))%n).reshape(1000,-1)[:,:n]; b=d[ix].mean(1); return 100*d.mean()/L[1].mean(),(b-d.mean()<=d.mean()).mean()<.05,(b-d.mean()<=d.mean()).mean()<.0125,100*R
if __name__=='__main__':
    print('noise x | mean VaR99 5d loss change % | sd across samples | power at 5% | power at 1.25% (Holm first step) | next-day R2 %')
    with ProcessPoolExecutor(4) as ex:
        for m in(0,.5,1,2,3): a=np.array(list(ex.map(one,[(1000*i+7,m) for i in range(300)],chunksize=15)),float); print(m,a[:,0].mean().round(2),a[:,0].std().round(2),a[:,1].mean().round(3),a[:,2].mean().round(3),a[:,3].mean().round(2))
