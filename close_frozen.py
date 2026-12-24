"""Frozen twin-price model on closing prices after 3 August 2026 (descriptive: these days were used in earlier rounds)."""
from panels import *
from twin_model import *
rng=np.random.default_rng(20261227); cap=.12
def rt_shares(r,q,g,first):
    """Real-time pooled shares, data since the reform, 15 day-pairs minimum, one extra day of lag."""
    W=np.zeros((len(r),3)); 
    for t in range(first+16,len(r)): s=np.zeros(len(r),bool); s[first+1:t]=True; W[t]=shares(r,q,s,g)
    return W
def boot(d,L=10,nb=10000): n=len(d); k=int(np.ceil(n/L)); i=((rng.integers(0,n,(nb,k))[:,:,None]+np.arange(L))%n).reshape(nb,-1)[:,:n]; return d[i].mean(1)
tr=np.asarray(dates<T1); f0=int(tr.sum())
for nm,ids in(('auction',TR),('control',CT)):
    r,g,gd=panel(ids); n,b,gg=r['NSE'].values,r['BSE'].values,gd.values; p=PV['NSE']; o_,h_,l_,c_,pc=[p[k][ids] for k in('o','h','l','c','pc')]
    gk=(.5*(h_-l_)**2-(2*np.log(2)-1)*(c_-o_)**2+(o_-pc)**2); gk=gk.where(gk<cap**2).clip(lower=1e-8).values; ev=np.arange(len(n))>=f0+16
    for tg,a,q,s in(('NSE close',n,b,gg),('BSE close',b,n,-gg)):
        W=rt_shares(a,q,s,f0); X=score(forecasts(a,q,s,gk,tr,W),a,tr,ev); print('\n',nm,tg,'shares at end',np.round(W[-1],3)); print(X.groupby(['h','model'])[['ratio','qlike','x0.01','q0.01','q0.025','fz','se','y2']].mean().assign(R2=lambda z:100*(1-z.se/z.y2)).drop(columns=['se','y2']).round(4).to_string())
        for h in(1,5):
            for c in('fz','qlike'):
                Y=X[X.h==h].pivot(index='i',columns='model',values=c)
                for m in('EWMA(0.995)','GARCH','HAR on range','Same, no noise layer'):
                    d=(Y['Twin-price model']-Y[m]).values; z=100/abs(Y[m].mean()); s_=boot(d); print(nm,tg,h,c,m,'%.3f [%.3f, %.3f] p=%.4f'%(d.mean()*z,*np.percentile(s_,[2.5,97.5])*z,(1+(s_-d.mean()<=d.mean()).sum())/(len(s_)+1)))
