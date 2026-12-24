"""Twin-price risk model and benchmarks for one panel. All parameters come from the training window only."""
import numpy as np, pandas as pd
from scipy.optimize import nnls
lag=lambda x:np.vstack([np.full((1,x.shape[1]),np.nan),x[:-1]])
def shares(r,q,tr,g=None):
    """Noise shares of fundamental variance: target price, other price, common part. r, q: returns at the target and the other venue."""
    ok=~np.isnan(r)&~np.isnan(q); r=np.where(ok,r,np.nan); q=np.where(ok,q,np.nan); m=lambda x,y:np.nansum(np.nanmean((x*y)[tr],1))
    v,a,b,c=m(r,r),m(lag(r),r),m(lag(q),q),(m(lag(r),q)+m(lag(q),r))/2; f=v+2*a
    if g is not None:   # Proposition 3: venue-specific parts from the gap, which stay valid if true returns are autocorrelated
        gl=lag(np.where(ok,g,np.nan)); c0=max(-c/f,0); return [c0+max(-m(gl,r)/f,0),c0+max(m(gl,q)/f,0),c0]
    w=[max(-a/f,0),max(-b/f,0),-c/f]; w[2]=min(max(w[2],0),.98*min(w[0],w[1])); return w
def ew(x,l,init):
    v=init.copy(); O=np.empty_like(x)
    for t in range(len(x)): v=np.where(np.isnan(x[t]),v,l*v+(1-l)*np.nan_to_num(x[t])); O[t]=v
    return O
def layer(r,g,w,l=.97):
    """Kalman layer. w: (T,3) noise shares, zero rows mean no noise. Returns mean, error variance over s2, noise-corrected squared innovations."""
    T,N=r.shape; s2=np.nanmean(r[:250]**2,0); d=np.zeros(N); P=np.zeros(N); M=np.zeros((T,N)); PP=np.zeros((T,N)); X=np.full((T,N),np.nan)
    for t in range(T):
        a,b,c=w[t]; one=g is None; ok=~np.isnan(r[t])&(True if one else ~np.isnan(g[t])); y=np.nan_to_num(r[t]); gg=0 if one else np.nan_to_num(g[t])
        al=1. if one or a+b-2*c<1e-9 else (b-c)/(a+b-2*c); om=a if one else al*al*a+(1-al)**2*b+2*al*(1-al)*c
        e=y-(1-al)*gg-d; Q=P+s2; V=Q+om*s2; K=Q/V; d=np.where(ok,d+K*e-y,0); P=np.where(ok,Q*(1-K),0); x=s2*e*e/V; X[t]=np.where(ok,x,np.nan); s2=np.where(ok,l*s2+(1-l)*x,s2); M[t]=d; PP[t]=P
    return M,PP,X
def garch(r,tr):
    f=np.nan_to_num(r); s2=np.nanvar(r[tr],0); best=np.full(r.shape[1],np.inf); BV=np.zeros_like(f); p=np.zeros(r.shape[1])
    for a in(.01,.02,.04,.06,.08,.1,.14,.2):
        for b in(.5,.6,.7,.8,.85,.9,.93,.96):
            if a+b>=.995: continue
            v=s2.copy(); W=np.empty_like(f); ll=0
            for t in range(len(f)):
                if tr[t]: ll=ll+np.log(v)+f[t]**2/v
                v=s2*(1-a-b)+a*f[t]**2+b*v; W[t]=v
            m=ll<best; best=np.where(m,ll,best); BV[:,m]=W[:,m]; p[m]=a+b
    return lambda h:(lambda k:BV*k+s2*(h-k))((1-p**h)/(1-p))
def roll(x,k): return pd.DataFrame(x).rolling(k,min_periods=1).mean().values
def core(x,gk,tr,hs):
    """Pooled non-negative regression of the next h days' variance on daily, weekly, monthly and slow averages of x and of the range."""
    L=np.nanmean(x[tr],0); Lg=np.nanmean(gk[tr],0); F=[np.clip(np.nan_to_num(roll(z/l,k),nan=1),0,20) for z,l in((x,L),(gk,Lg)) for k in(1,5,22)]; F+=[ew(z/l,.995,np.ones(x.shape[1])) for z,l in((x,L),(gk,Lg))]+[np.ones_like(x)]
    o={}
    for h in hs:
        y=pd.DataFrame(x/L).rolling(h,min_periods=h).mean().shift(-h).clip(upper=20).values; i=tr.copy(); e=np.where(tr)[0][-1]; i[e-h+1:]=False; i[:30]=False
        A=np.column_stack([z[i].ravel() for z in F]); Y=y[i].ravel(); k=~np.isnan(Y); b,_=nnls(A[k],Y[k]); o[h]=np.clip(sum(c*z for c,z in zip(b,F)),.05,None)*L*h
    return o
def forecasts(r,q,g,gk,tr,w=None,hs=(1,5)):
    """name -> {h: (mean, variance)}. w: real-time (T,3) shares; default: constant shares from the training window."""
    T,N=r.shape; Z=np.zeros((T,N)); 
    W=np.tile(shares(r,q,tr,g),(T,1)) if w is None else w
    M,P,X=layer(r,g,W); C=core(X,gk,tr,hs); s=C[1]; o={'Twin-price model':{h:(M,P+C[h]+W[:,:1]*s) for h in hs}}
    M1,P1,X1=layer(r,None,W); C1=core(X1,gk,tr,hs); o['Same, own price only']={h:(M1,P1+C1[h]+W[:,:1]*C1[1]) for h in hs}
    C0=core(r**2,gk,tr,hs); o['Same, no noise layer']={h:(Z,C0[h]) for h in hs}
    i=np.nanmean(r[:250]**2,0)
    for l in(.94,.995): E=ew(r**2,l,i); o[f'EWMA({l})']={h:(Z,h*E) for h in hs}
    f=garch(r,tr); o['GARCH']={h:(Z,f(h)) for h in hs}
    L=np.nanmean(gk[tr],0); F=[np.clip(np.nan_to_num(roll(gk/L,k),nan=1),0,20) for k in(1,5,22)]+[np.ones_like(r)]; Lr=np.nanmean(r[tr]**2,0); H={}
    for h in hs:
        y=pd.DataFrame(r).rolling(h,min_periods=h).sum().shift(-h).values**2/h/Lr; j=tr.copy(); e=np.where(tr)[0][-1]; j[e-h+1:]=False; j[:30]=False; A=np.column_stack([z[j].ravel() for z in F]); Y=np.clip(y[j].ravel(),None,20); k=~np.isnan(Y); b=np.linalg.lstsq(A[k],Y[k],rcond=None)[0]; H[h]=(Z,np.clip(sum(c*z for c,z in zip(b,F)),.05,None)*Lr*h)
    o['HAR on range']=H
    if g is not None: E=ew(r**2,.995,i); o['Other price as truth']={h:(-np.nan_to_num(g),h*E) for h in hs}
    return o
def score(o,r,tr,ev,hs=(1,5)):
    """Daily average losses in the evaluation window; scale and quantiles come from the training window."""
    R=[]
    for h in hs:
        y=pd.DataFrame(r).rolling(h,min_periods=h).sum().shift(-h).values; c=tr.copy(); c[:60]=False; c[np.where(tr)[0][-1]-h+1:]=False; e=ev.copy(); e[len(e)-h:]=False
        for k,f in o.items():
            m,v=f[h]; z=((y-m)/np.sqrt(v))[c]; z=z[~np.isnan(z)]; k2=(z**2).mean(); Y,Mm,V=y[e],m[e],v[e]; sd=np.sqrt(V); s=(Y-Mm)**2/(V*k2); d={'ratio':s,'qlike':np.log(V*k2)+s,'se':(Y-Mm)**2,'y2':Y**2}
            for p in(.01,.025):
                qz=np.quantile(z,p); a=Mm+sd*qz; b=np.minimum(Mm+sd*z[z<=qz].mean(),-1e-4); a=np.minimum(a,-1e-5); hit=np.where(np.isnan(Y),np.nan,Y<a); d[f'x{p}']=hit; d[f'q{p}']=100*(p-hit)*(Y-a)
                if p==.025: d['fz']=-(hit*(a-Y))/(p*b)+a/b+np.log(-b)-1
            D=pd.DataFrame({n:np.nanmean(np.where(np.isnan(Y),np.nan,x),1) for n,x in d.items()}); D['i']=np.where(e)[0]; D['h']=h; D['model']=k; R.append(D)
    return pd.concat(R)
