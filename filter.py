"""Twin-close filter, benchmark risk models and forecast tests (second-round plan)."""
from panels import *
import sys, pickle
cap=.12; LEV=(.01,.025,.05)
def noise(ids):
    """Real-time pooled noise shares relative to fundamental variance: data since 3 Aug, observed by the origin's close less one day."""
    r,g,gd=panel(ids); n,b=r['NSE'],r['BSE']; m=lambda z:z.mean(1); lag=lambda z:z.shift(1)
    s=pd.DataFrame({'v':m(n*n),'aN':m(lag(n)*n),'aB':m(lag(b)*b),'nb':m(lag(n)*b),'bn':m(lag(b)*n)})   # row t: pair (t-1,t)
    s=s[(s.index>dates[dates>=T1][0])]; c=s.cumsum(); c=c[np.arange(len(c))>=14]; f=c.v+2*c.aN
    w=pd.DataFrame({'N':(-c.aN/f).clip(lower=0),'B':(-c.aB/f).clip(lower=0),'c':-(c.nb+c.bn)/2/f}); w['rho']=(c.aN/c.v)
    w['c']=np.minimum(w.c,.98*np.minimum(w.N,w.B)).clip(lower=0)
    return w.shift(1).reindex(dates)     # one extra day of lag
def init(X): return np.nanmean(X[:250]**2,0)
def ewma(R,l):
    X=R.values; v=init(X); O=np.empty_like(X)
    for t in range(len(X)): x=X[t]; v=np.where(np.isnan(x),v,l*v+(1-l)*np.nan_to_num(x)**2); O[t]=v
    return O            # O[t] uses data to t
def kf(ids,w,l,twin=True):
    r,g,gd=panel(ids); n=r['NSE'].values; G=gd.values; Tn,Nn=n.shape; s2=init(n); d=np.zeros(Nn); P=np.zeros(Nn)
    M=np.zeros((Tn,Nn)); PP=np.zeros((Tn,Nn)); S2=np.empty((Tn,Nn)); W=w[['N','B','c']].values
    for t in range(Tn):
        x=n[t]; gg=G[t]; ok=~np.isnan(x)&(~np.isnan(gg) if twin else True); x0=np.nan_to_num(x); g0=np.nan_to_num(gg)
        if np.isnan(W[t,0]) or W[t,0]<=0: k1=np.ones(Nn); omega=0.; a=1.; wn=0.
        else:
            wn,wb,c=W[t]; 
            if twin: a=(wb-c)/max(wn+wb-2*c,1e-9); omega=a*a*wn+(1-a)**2*wb+2*a*(1-a)*c
            else: a=1.; omega=wn
        e=x0-(1-a)*g0-d                       # innovation of the best blend of the closes
        Pp=P+s2; Vv=Pp+omega*s2; K=Pp/Vv
        dn=d+K*e-x0; Pn=Pp*(1-K); d=np.where(ok,dn,0); P=np.where(ok,Pn,0*Pn)
        s2=np.where(ok,l*s2+(1-l)*s2*e*e/Vv,s2)
        M[t]=d; PP[t]=P; S2[t]=s2
    wn=np.nan_to_num(w.N.values)[:,None]
    return M,lambda h:PP+h*S2+wn*S2,S2
def garch(R,gjr=False):
    X=R.values; n0=(R.index<T1).sum(); f=np.nan_to_num(X); s2=np.nanvar(X[:n0],0); Nn=X.shape[1]
    grid=[(a,q,b) for a in(.01,.02,.04,.06,.08,.1,.14,.2) for q in((0,.03,.06,.1,.15) if gjr else (0,)) for b in(.5,.6,.7,.8,.85,.9,.93,.96) if a+q/2+b<.995]
    best=np.full(Nn,np.inf); BV=np.zeros_like(f); PM=np.zeros((Nn,3))
    for a,q,b in grid:
        v=s2.copy(); W=np.empty_like(f); ll=np.zeros(Nn)
        for t in range(len(f)):
            if t<n0: ll+=np.log(v)+f[t]**2/v
            v=s2*(1-a-q/2-b)+(a+q*(f[t]<0))*f[t]**2+b*v; W[t]=v
        m=ll<best; best[m]=ll[m]; BV[:,m]=W[:,m]; PM[m]=(a,q,b)
    p=PM@np.array([1,.5,1]); 
    return BV,(lambda h:(lambda k:BV*k+s2*(h-k))((1-p**h)/(1-p))),p,s2
def models(ids,w):
    r,g,gd=panel(ids); n=r['NSE']; Z=np.zeros(n.shape); out={}
    for l in(.94,.97,.995):
        E=ewma(n,l); out[f'EWMA({l})']=(Z,lambda h,E=E:h*E)
        for tw,nm in((True,'Twin-close filter'),(False,'Single-close filter')):
            M,f,_=kf(ids,w,l,tw); out[f'{nm}({l})']=(M,f)
    M,f,_=kf(ids,w,.94,True); out['Twin filter, no mean(0.94)']=(Z,f)
    ra=w.rho.fillna(0).values[:,None]; E=ewma(n*np.sqrt(np.clip(1+2*ra,.01,None)),.94); out['Roll-corrected EWMA']=(Z,lambda h,E=E:E*(h-2*ra/(1+2*ra)))
    B,f,p,s2=garch(n); out['GARCH']=(Z,f); B,f,_,_=garch(n,True); out['GJR-GARCH']=(Z,f)
    # MA(1)-GARCH: theta from the pooled real-time autocorrelation, zero before the reform
    th=np.array([0 if abs(x)<1e-9 else (1-np.sqrt(1-4*min(abs(x),.49)**2))/(2*x) for x in ra[:,0]]); e=np.zeros(n.shape); q=np.zeros(n.shape[1]); X=np.nan_to_num(n.values)
    for t in range(len(X)): q=X[t]-th[t]*q; e[t]=q
    B,f,p,s2=garch(pd.DataFrame(e,n.index,n.columns)); T_=th[:,None]
    k=lambda h:(1-p**h)/(1-p)
    out['MA(1)-GARCH']=(T_*e,lambda h:B+(1+T_)**2*(f(h)-B))
    o=PV['NSE']['o'][ids]; oc=PV['NSE']['pc'][ids]; c=PV['NSE']['c'][ids]; oo=(o-oc)+(c-o).shift(1); oo=oo.where(oo.abs()<cap); oo=oo.sub(oo.mean(1),axis=0)
    E=ewma(oo,.94); out['Open-to-open EWMA']=(Z,lambda h,E=E:h*E)
    H,L=PV['NSE']['h'][ids],PV['NSE']['l'][ids]; gk=((o-oc)**2+.5*(H-L)**2-(2*np.log(2)-1)*(c-o)**2).clip(lower=1e-8); gk=gk.where(gk<cap**2); E=ewma(np.sqrt(gk),.94); out['Range EWMA']=(Z,lambda h,E=E:h*E)
    lr=gk[gk.index<T1].mean(); z=(gk/lr).fillna(1).clip(upper=20); F_=[z,z.rolling(5,min_periods=1).mean(),z.rolling(22,min_periods=1).mean()]
    def har(h):
        y=(n**2).rolling(h,min_periods=h).sum().shift(-h)/lr; i=(np.arange(len(n))>=30)&(np.arange(len(n))<(n.index<T1).sum()-h); A=np.column_stack([np.ones(i.sum()*n.shape[1])]+[a.values[i].ravel() for a in F_]); yy=y.values[i].ravel(); k=~np.isnan(yy); b=np.linalg.lstsq(A[k],yy[k],rcond=None)[0]
        return np.clip(b[0]+sum(b[j+1]*F_[j].values for j in range(3)),.05,None)*lr.values
    out['HAR on range']=(Z,har)
    return n,out
def evaluate(ids,w,hs=(1,5,10)):
    n,out=models(ids,w); pre=(n.index<T1); T0=w.N.first_valid_index(); res={}; W=[]
    for h in hs:
        y=n.rolling(h,min_periods=h).sum().shift(-h).values; cal=np.arange(len(n)); cal=(cal>=120)&(cal<pre.sum()-h); ev=(n.index>=T0)&(np.arange(len(n))<len(n)-h)
        for k,(M,f) in out.items():
            V=f(h); sd=np.sqrt(V); z=(y-M)/sd; zc=z[cal]; zc=zc[~np.isnan(zc)]; k2=(zc**2).mean(); Y,MM,SD=y[ev],M[ev],sd[ev]; VV=V[ev]*k2
            q0=(Y-MM)**2/VV; d={'mse':np.nanmean((Y-MM)**2,1),'y2':np.nanmean(Y**2,1),'ratio':np.nanmean(q0,1),'qlike':np.nanmean(np.where(np.isnan(Y),np.nan,np.log(VV)+q0),1)}
            for p in LEV:
                qz=np.quantile(zc,p); ez=zc[zc<=qz].mean(); v=MM+SD*qz; e=MM+SD*ez; hit=(Y<v); d[f'x{p}']=np.where(np.isnan(Y),np.nan,hit); d[f'x{p}']=np.nanmean(d[f'x{p}'],1); d[f'q{p}']=np.nanmean((p-hit)*(Y-v),1)*100
                e=np.minimum(e,-1e-4); fz=-(hit*(v-Y))/(p*e)+v/e+np.log(-e)-1; d[f'fz{p}']=np.nanmean(np.where(np.isnan(Y),np.nan,fz),1)
            x=pd.DataFrame(d,index=n.index[ev]); x['h']=h; x['model']=k; W.append(x)
    return pd.concat(W)
if __name__=='__main__':
    wT,wC=noise(TR),noise(CT); print(wT.dropna().iloc[[0,20,40,-1]].round(4)); print(wC.dropna().iloc[[0,-1]].round(4))
    A=evaluate(TR,wT); C=evaluate(CT,wC); C_=evaluate(CT,wT); pickle.dump((A,C,C_,wT,wC),open('data/fc.pkl','wb'))
    pd.set_option('display.width',220)
    for nm,X in(('AUCTION',A),('CONTROL own shares',C),('CONTROL auction shares',C_)):
        print(nm,X[X.h==1].index.nunique()//1,'origins from',X.index.min().date()); print(X.groupby(['h','model'])[['ratio','qlike','x0.01','x0.05','q0.01','q0.05','fz0.025','mse','y2']].mean().assign(mse=lambda z:100*(1-z.mse/z.y2)).drop(columns='y2').rename(columns={'mse':'R2%'}).round(4).to_string())
