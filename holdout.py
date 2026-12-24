"""Third-round holdout: opening prices, 2015 to July 2024. Needs data/old from download_old.py."""
import numpy as np, pandas as pd, glob, os, zipfile, warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
from twin_model import *
def rd(f):
    ex,d=os.path.basename(f)[:3],os.path.basename(f)[4:12]
    try:
        z=zipfile.ZipFile(f); x=pd.read_csv(z.open(z.namelist()[0]),encoding='latin1',engine='python',on_bad_lines='skip',index_col=False) if ex=='BSE' and d in('20220207','20220715','20220722') else pd.read_csv(z.open(z.namelist()[0]),encoding='latin1',low_memory=False); x.columns=[c.strip() for c in x.columns]
        if ex=='NSE': x=x[x.SERIES=='EQ']; o=pd.DataFrame({'id':x.SYMBOL.astype(str).str.strip(),'isin':x.ISIN if 'ISIN' in x else None,'tv':x.TOTTRDVAL})
        else: x=x[x.SC_TYPE.astype(str).str.strip()=='Q']; o=pd.DataFrame({'id':x.SC_CODE.astype(int).astype(str),'isin':x.ISIN_CODE if 'ISIN_CODE' in x else None,'tv':x.NET_TURNOV})
        for a,b in zip('ohlcp',('OPEN','HIGH','LOW','CLOSE','PREVCLOSE')): o[a]=pd.to_numeric(x[b],errors='coerce').values.astype('float64')
        o['date']=pd.Timestamp(d); o['ex']=ex; return o
    except Exception as e: print('unreadable',f,type(e).__name__); return None
def load():
    if os.path.exists('data/old.pkl'): return pd.read_pickle('data/old.pkl')
    with ProcessPoolExecutor(4) as e: D=pd.concat([x for x in e.map(rd,sorted(glob.glob('data/old/*.zip')),chunksize=50) if x is not None])
    N,B=D[D.ex=='NSE'],D[D.ex=='BSE']; k=B.dropna(subset=['isin'])[['id','isin']].drop_duplicates(); k=k[k['isin'].astype(str).str.startswith('INE')]; i2c=k.drop_duplicates('isin',keep='last').set_index('isin').id
    s=N.dropna(subset=['isin'])[['id','isin']].drop_duplicates(); s['code']=s['isin'].map(i2c); s2c=s.dropna(subset=['code']).drop_duplicates('id',keep='last').set_index('id').code
    D=pd.concat([N.assign(key=N.id.map(s2c)),B.assign(key=B.id)]).dropna(subset=['key']); D=D[D.key.isin(set(s2c))].drop_duplicates(['date','ex','key']); D.to_pickle('data/old.pkl'); return D
def panels(D):
    P={ex:{c:D[D.ex==ex].pivot(index='date',columns='key',values=c) for c in('o','h','l','c','p','tv')} for ex in('NSE','BSE')}
    ix=P['NSE']['o'].index.intersection(P['BSE']['o'].index); co=P['NSE']['o'].columns.intersection(P['BSE']['o'].columns); return {e:{k:v.reindex(index=ix,columns=co) for k,v in q.items()} for e,q in P.items()},ix
def year(P,ix,y,lim=.05,cap=.12):
    w=(ix.year>=y-2)&(ix.year<=y); tr=ix[w].year<y; ev=ix[w].year==y; sub=lambda e,k:P[e][k][w]
    full=(sub('NSE','o')[tr].notna()&sub('BSE','o')[tr].notna()).mean()>=.95; tv=sub('NSE','tv')[ix[w].year==y-1].median(); ids=list(tv[full[full].index].sort_values(ascending=False).index[:200])
    L={(e,k):np.log(sub(e,k)[ids].where(lambda z:z>0)) for e in P for k in 'ohlcp'}
    f=lambda e:(lambda r:r.where(r.abs()<cap))((L[e,'o']-L[e,'p'])+(L[e,'c']-L[e,'o']).shift(1)); n,b=f('NSE'),f('BSE'); g=L['BSE','o']-L['NSE','o']; g=g.where(g.abs()<lim); ok=n.notna()&b.notna()&g.notna()
    n,b,g=[z.where(ok).sub(z.where(ok).mean(axis=1),axis=0).values for z in(n,b,g)]
    gk=(.5*(L['NSE','h']-L['NSE','l'])**2-(2*np.log(2)-1)*(L['NSE','c']-L['NSE','o'])**2).shift(1)+(L['NSE','o']-L['NSE','p'])**2; gk=gk.where(gk<cap**2).clip(lower=1e-8).values
    keep=(~np.isnan(n[tr])).mean(0)>.9; n,b,g,gk=[z[:,keep] for z in(n,b,g,gk)]; out=[]; info=[]
    for nm,r,q,s in(('BSE open',b,n,g),('NSE open',n,b,-g)):
        gl=lag(np.where(np.isnan(r),np.nan,s)); v=np.nansum((r**2)[ev]); info.append((y,nm,keep.sum(),ev.sum(),100*-np.nansum((gl*r)[ev])/v,100*np.nansum((s**2)[ev])/v,100*np.nansum((lag(r)*r)[ev])/v))
        x=score(forecasts(r,q,s,gk,tr),r,tr,ev); x['date']=ix[w][x.i.values]; x['target']=nm; out.append(x)
    return pd.concat(out),info
def boot(d,L,rng,nb=10000): n=len(d); k=int(np.ceil(n/L)); i=((rng.integers(0,n,(nb,k))[:,:,None]+np.arange(L))%n).reshape(nb,-1)[:,:n]; return d[i].mean(1)
if __name__=='__main__':
    D=load(); P,ix=panels(D); print('days',len(ix),ix[0].date(),ix[-1].date(),'matched stocks',P['NSE']['o'].shape[1]); rng=np.random.default_rng(20261226)
    Q=[year(P,ix,y) for y in range(2015,2025)]; X=pd.concat([q[0] for q in Q]); I=pd.DataFrame([i for q in Q for i in q[1]],columns=['year','target','stocks','days','own noise share %','gap var %','autocov %']); X.to_pickle('data/holdout.pkl'); print(I.round(2).to_string())
    pd.set_option('display.width',220); T='Twin-price model'
    print(X.groupby(['target','h','model'])[['ratio','qlike','x0.01','q0.01','q0.025','fz','se','y2']].mean().assign(R2=lambda z:100*(1-z.se/z.y2)).drop(columns=['se','y2']).round(4).to_string())
    pv=[]; print('\nTwin-price model minus benchmark, percent of benchmark loss')
    for tg in('BSE open','NSE open'):
        for h in(1,5):
            for c in('fz','qlike','q0.01'):
                Y=X[(X.target==tg)&(X.h==h)].pivot(index='date',columns='model',values=c)
                for m in Y.columns.drop(T):
                    d=(Y[T]-Y[m]).values; s=boot(d,20,rng); z=100/abs(Y[m].mean()); p=(1+(s-d.mean()<=d.mean()).sum())/(len(s)+1); print(tg,h,c,m,'%.3f [%.3f, %.3f] p=%.4f n=%d t=%.1f'%(d.mean()*z,*np.percentile(s,[2.5,97.5])*z,p,len(d),d.mean()/s.std()))
                    if tg=='BSE open' and c=='fz' and m in('EWMA(0.995)','GARCH','HAR on range','Same, no noise layer'): pv.append((h,m,p))
    run=0; print('\nPrimary tests, Holm over',len(pv))
    for i,(h,m,p) in enumerate(sorted(pv,key=lambda a:a[2])): run=max(run,min(1,p*(len(pv)-i))); print(h,m,'raw %.4f adj %.4f'%(p,run))
    print('\nGain by year in FZ0, percent, against the same model without the noise layer'); G=[]
    for tg in('BSE open','NSE open'):
        for h in(1,5):
            Y=X[(X.target==tg)&(X.h==h)].pivot(index='date',columns='model',values='fz'); z=Y.groupby(Y.index.year).mean(); r=100*(z['Same, no noise layer']-z[T])/z['Same, no noise layer'].abs(); print(tg,h,r.round(3).to_dict()); 
            print('   years in which it beats every benchmark but the model variants:',int(sum(z.loc[y,T]<z.loc[y,['EWMA(0.94)','EWMA(0.995)','GARCH','HAR on range','Same, no noise layer']].min() for y in z.index)),'of',len(z)); 
            if h==1: G+= [(y,tg,v) for y,v in r.items()]
    G=pd.DataFrame(G,columns=['year','target','gain']).merge(I,on=['year','target']); G.to_csv('data/gain_by_year.csv',index=False); print('correlation of one-day gain with own noise share, 20 venue-years: %.3f, rank %.3f'%(G.gain.corr(G['own noise share %']),G.gain.corr(G['own noise share %'],method='spearman')))
    for t,z in G.groupby('target'): print(t,'within venue %.3f'%z.gain.corr(z['own noise share %']))
