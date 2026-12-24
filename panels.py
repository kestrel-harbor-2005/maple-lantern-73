"""Shared panels: samples, prices and daily moments. Uses data/cash.pkl and data/futp.pkl from replicate.py."""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
D=pd.read_pickle("data/cash.pkl"); F=pd.read_pickle("data/futp.pkl")
N=D[D.ex=='NSE']; sym=N.sort_values('TradDt').drop_duplicates('TckrSymb',keep='last').set_index('TckrSymb').ISIN
F['ISIN']=F.TckrSymb.map(sym)
dates=pd.DatetimeIndex(sorted(N.TradDt.unique()))
T1,T2=pd.Timestamp('2026-08-03'),pd.Timestamp('2026-12-07')
fo=F[(F.TradDt>='2026-07-01')].groupby('ISIN').TradDt.nunique(); need=((dates>='2026-07-01')&(dates<='2026-12-23')).sum()
treatedL=sorted(fo[fo>=need-3].index); everfo=set(F.ISIN.dropna())
pre=N[(N.TradDt<T1)&(N.TradDt>='2026-02-01')].groupby('ISIN').TtlTrfVal.agg(['median','size'])
cov=N[N.TradDt>='2025-01-01'].groupby('ISIN').size(); full=cov[cov>=.98*(dates>='2025-01-01').sum()].index
bs=D[(D.ex=='BSE')&(D.TradDt>='2025-01-01')].groupby('ISIN').size(); full=full.intersection(bs[bs>=.97*(dates>='2025-01-01').sum()].index)
TR=[i for i in treatedL if i in full]
CT=list(pre['median'][[i for i in full if i not in everfo and i in pre.index]].sort_values(ascending=False).index[:200])
print('F&O whole window',len(treatedL),'treated used',len(TR),'control',len(CT),len(dates),dates[0],dates[-1], 'median turnover cr',pre['median'][TR].median()/1e7,pre['median'][CT].median()/1e7)
PV={}
for ex in('NSE','BSE'):
    d=D[(D.ex==ex)&D.ISIN.isin(TR+CT)]
    PV[ex]={k:np.log(d.pivot(index='TradDt',columns='ISIN',values=c).reindex(dates).where(lambda z:z>0)) for k,c in dict(o='OpnPric',h='HghPric',l='LwPric',c='ClsPric',last='LastPric',pc='PrvsClsgPric').items()}
    PV[ex]['tv']=d.pivot(index='TradDt',columns='ISIN',values='TtlTrfVal').reindex(dates)
FV={k:np.log(F[F.ISIN.isin(TR)].drop_duplicates(['TradDt','ISIN']).pivot(index='TradDt',columns='ISIN',values=k).reindex(dates)) for k in('fcls','flast','fstl')}
def reg(ix): return np.where(ix<T1,'A',np.where(ix<T2,'B','C'))
def panel(ids,cap=.12):
    c={ex:PV[ex]['c'][ids] for ex in PV}; r={}
    for ex in c:
        x=c[ex]-PV[ex]['pc'][ids]; x=x.where(x.abs()<cap); r[ex]=x.sub(x.mean(1),axis=0)
    ok=r['NSE'].notna()&r['BSE'].notna(); r={k:v.where(ok) for k,v in r.items()}
    g=c['NSE']-c['BSE']; g=g.where(g.abs()<.05); gd=g.sub(g.mean(1),axis=0)
    return r,g,gd
# ---- Daily moments (Section 5) ----
def daily(ids,fut=None,cap=.12):
    r,g,gd=panel(ids,cap); n,b=r['NSE'],r['BSE']; n1,b1=n.shift(-1),b.shift(-1)
    m=lambda z:z.mean(1)
    s=pd.DataFrame({'v':m(n**2),'vb':m(b**2),'a':m(n*n1),'ab':m(b*b1),'nb':m(n*b1),'bn':m(b*n1),'G':m(gd**2),'dN':-m(gd*n1),'dB':m(gd*b1),'gg':m(gd*gd.shift(-1)),'a2':m(n*n.shift(-2)),'a3':m(n*n.shift(-3)),'med':g.abs().median(axis=1)*1e4})
    if fut is not None:
        for k,ex,q in(('fN','NSE',n1),('fB','BSE',b1)):
            z=PV[ex]['c'][ids]-FV[fut][ids]; z=z.where(z.abs()<.06); z=z.sub(z.mean(1),axis=0); s[k]=-m(z*q)
            if ex=='NSE': s['Z']=m(z**2)
    s['R']=reg(s.index); nxt=list(s.R[1:])+['x']
    return s[s.R.values==np.array(nxt)]
