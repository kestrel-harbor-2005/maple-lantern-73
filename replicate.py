"""Replication code for "When the Close Changes Its Meaning".
Downloads public NSE and BSE daily files (about 1.4 GB) into ./data and prints the estimates.
Needs Python 3.10+, numpy, pandas and scipy.
"""
from collections import Counter

# ---- Download 2026 cash files ----
import urllib.request, datetime as dt, io, zipfile, os, time
from concurrent.futures import ThreadPoolExecutor
os.makedirs('data/raw',exist_ok=True)
H={'User-Agent':'Mozilla/5.0','Accept':'*/*','Referer':'https://www.bseindia.com/'}
def get(ex,d):
    s=d.strftime('%Y%m%d'); f=f'data/raw/{ex}_{s}.csv'
    if os.path.exists(f): return (ex,s,'ok')
    u=(f'https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{s}_F_0000.csv.zip' if ex=='NSE' else
       f'https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{s}_F_0000.CSV')
    for k in range(2):
        try:
            b=urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=30).read()
            if ex=='NSE': z=zipfile.ZipFile(io.BytesIO(b)); b=z.read(z.namelist()[0])
            if not b.startswith(b'TradDt'): return (ex,s,'notcsv '+str(b[:60]))
            open(f,'wb').write(b); return (ex,s,'ok')
        except urllib.error.HTTPError as e: r=f'HTTP {e.code}'; 
        except Exception as e: r=str(e)[:100]
        time.sleep(1)
    return (ex,s,r)
print(get('NSE',dt.date(2026,8,3)),get('BSE',dt.date(2026,8,3)))
print(open('data/raw/NSE_20260803.csv').read(700) if os.path.exists('data/raw/NSE_20260803.csv') else '')
days=[d for i in range(365) if (d:=dt.date(2026,1,1)+dt.timedelta(i)).weekday()<5 and d<=dt.date(2026,12,24)]
with ThreadPoolExecutor(4) as ex: res=list(ex.map(lambda a:get(*a),[(e,d) for d in days for e in('NSE','BSE')]))
from collections import Counter
print(Counter((r[0],r[2][:12]) for r in res)); print([r for r in res if r[2]!='ok'][:50])

# ---- Download earlier files and futures ----
import urllib.error
days=[d for i in range(1000) if (d:=dt.date(2024,7,8)+dt.timedelta(i))<=dt.date(2026,12,24) and d.weekday()<5]
def job(a):
    e,d=a
    if e!='FO': return get(e,d)
    s=d.strftime('%Y%m%d'); f=f'data/fut/{s}.csv'
    if os.path.exists(f): return (e,s,'ok')
    u=f'https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{s}_F_0000.csv.zip'
    for k in range(2):
        try:
            b=urllib.request.urlopen(urllib.request.Request(u,headers=H),timeout=60).read()
            z=zipfile.ZipFile(io.BytesIO(b)); L=z.read(z.namelist()[0]).decode().splitlines()
            open(f,'w').write('\n'.join([L[0]]+[l for l in L[1:] if l.split(',')[4] in('STF','IDF')])); return (e,s,'ok')
        except urllib.error.HTTPError as x: r=f'HTTP {x.code}'
        except Exception as x: r=str(x)[:80]
        time.sleep(1)
    return (e,s,r)
os.makedirs('data/fut',exist_ok=True)
with ThreadPoolExecutor(5) as ex: res2=list(ex.map(job,[(e,d) for d in days for e in('NSE','BSE','FO')]))
print(Counter((r[0],r[2][:10]) for r in res2))
bad={e:{r[1] for r in res2 if r[0]==e and r[2]!='ok'} for e in('NSE','BSE','FO')}
print({e:sorted(bad[e]-bad['NSE']) for e in bad}, sorted(bad['NSE']-bad['BSE']))
print(open('data/fut/20260803.csv').read(900))

# ---- Build panels ----
import pandas as pd, numpy as np, glob, os, warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor
print(open('data/fut/20260803.csv').read(700))
def rd(f):
    ex=os.path.basename(f)[:3]
    x=pd.read_csv(f,usecols=['TradDt','ISIN','TckrSymb','SctySrs','OpnPric','HghPric','LwPric','ClsPric','LastPric','PrvsClsgPric','TtlTrfVal','TtlNbOfTxsExctd'],low_memory=False)
    x=x[x.SctySrs=='EQ'] if ex=='NSE' else x[x.ISIN.astype(str).str.startswith('INE')]
    x['ex']=ex; return x.drop(columns='SctySrs')
with ThreadPoolExecutor(4) as e: D=pd.concat(e.map(rd,sorted(glob.glob('data/raw/*.csv'))))
D['TradDt']=pd.to_datetime(D.TradDt); D=D.drop_duplicates(['TradDt','ISIN','ex'])
D.to_pickle('data/cash.pkl')
def rf(f):
    x=pd.read_csv(f,low_memory=False); x=x[x.FinInstrmTp=='STF'].sort_values('XpryDt')
    x['n']=x.groupby('TckrSymb').cumcount()
    a=x[x.n==0].set_index('TckrSymb'); b=x[x.n==1].set_index('TckrSymb')
    c=pd.DataFrame({'exp':a.XpryDt,'fcls':a.ClsPric,'flast':a.LastPric,'fstl':a.SttlmPric,'und':a.UndrlygPric,'f2cls':b.ClsPric,'f2last':b.LastPric,'vol':a.TtlTradgVol,'vol2':b.TtlTradgVol})
    c['TradDt']=pd.to_datetime(x.TradDt.iloc[0]); return c.reset_index()
with ThreadPoolExecutor(4) as e: F=pd.concat(e.map(rf,sorted(glob.glob('data/fut/*.csv'))))
F.to_pickle('data/futp.pkl')
print(D.groupby('ex').TradDt.agg(['nunique','min','max','size'])); print(F.TradDt.nunique(),F.groupby('TradDt').size().describe())
for d in('2026-07-31','2026-08-03','2026-12-10'):
    z=F[F.TradDt==d]; print(d,len(z),'share fcls==flast',(z.fcls==z.flast).mean(),'share stl==cls',(z.fstl==z.fcls).mean(),'und==?',z[['TckrSymb','und','fcls','flast','exp']].head(2).values.tolist())

# ---- Samples and regimes ----
for s in('2025-02-01','2026-02-01','2026-11-08','2024-11-01','2025-10-21'):
    d=dt.date.fromisoformat(s); print(s,get('NSE',d),get('BSE',d),job(('FO',d)))
with ThreadPoolExecutor(4) as e: D=pd.concat(e.map(rd,sorted(glob.glob('data/raw/*.csv'))))
D['TradDt']=pd.to_datetime(D.TradDt); D=D.drop_duplicates(['TradDt','ISIN','ex']); D.to_pickle('data/cash.pkl')
with ThreadPoolExecutor(4) as e: F=pd.concat(e.map(rf,sorted(glob.glob('data/fut/*.csv'))))
F.to_pickle('data/futp.pkl')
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
def daily(ids,fut=None,cap=.12):
    r,g,gd=panel(ids,cap); n,b=r['NSE'],r['BSE']; n1,b1=n.shift(-1),b.shift(-1)
    m=lambda z:z.mean(1)
    s=pd.DataFrame({'v':m(n**2),'vb':m(b**2),'a':m(n*n1),'ab':m(b*b1),'nb':m(n*b1),'bn':m(b*n1),'G':m(gd**2),'dN':-m(gd*n1),'dB':m(gd*b1),'gg':m(gd*gd.shift(-1)),'a2':m(n*n.shift(-2)),'med':g.abs().median(1)*1e4})
    if fut is not None:
        z=PV['NSE']['c'][ids]-FV[fut][ids]; z=z.where(z.abs()<.06); z=z.sub(z.mean(1),axis=0)
        s['fN']=-m(z*n1); s['Z']=m(z**2)
        zb=PV['BSE']['c'][ids]-FV[fut][ids]; zb=zb.where(zb.abs()<.06); zb=zb.sub(zb.mean(1),axis=0); s['fB']=-m(zb*b1)
    s['R']=reg(s.index); s=s[(s.R==np.r_[s.R.values[1:],'x'])]  # both days in the same regime
    return s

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
S=daily(TR,'flast'); S0=daily(CT)
def show(s,cols): return pd.concat({k:(s[s.R==k][cols].sum()/s[s.R==k].v.sum()) for k in 'ABC'},axis=1).round(4)
cols=['vb','a','ab','nb','bn','a2','a3','G','dN','dB','gg']
print('treated\n',show(S,cols+['fN','fB','Z']).to_string()); print('control\n',show(S0,cols).to_string())
d_=lambda s:s.groupby('R').agg(n=('v','size'),vol=('v',lambda x:100*x.mean()**.5),med=('med','mean'))
print(d_(S),d_(S0))
mm=lambda s,c:(s.groupby(s.index.to_period('M'))[c].sum()/s.groupby(s.index.to_period('M')).v.sum())
print(pd.DataFrame({'a_T':mm(S,'a'),'a_C':mm(S0,'a'),'G_T':mm(S,'G'),'G_C':mm(S0,'G'),'dN_T':mm(S,'dN'),'dB_T':mm(S,'dB'),'fN_T':mm(S,'fN')}).round(4).to_string())

# ---- Bootstrap, pretend reforms, robustness (Section 5) ----
rng=np.random.default_rng(20261224); RES={}
def bs(s,cols,nb=5000,L=5):
    a=s[['v']+cols].fillna(0).values; n=len(a); L=min(L,max(1,n//4)); k=int(np.ceil(n/L))
    ix=((rng.integers(0,n,(nb,k))[:,:,None]+np.arange(L))%n).reshape(nb,-1)[:,:n]
    z=a[ix].sum(1); return a[:,1:].sum(0)/a[:,0].sum(), z[:,1:]/z[:,:1]
ci=lambda b:np.percentile(b,[2.5,97.5],axis=0)
C1=['a','a2','G','dN','dB','nb','bn']
tab={}
for nm,s in(('T',S),('C',S0)):
    for k in 'ABC': tab[nm,k]=bs(s[s.R==k],C1+(['fN'] if nm=='T' else []))
for nm in 'TC':
    for k in 'ABC':
        e,b=tab[nm,k]; q=ci(b); print(nm,k,'  '.join(f'{c} {e[i]:.4f}[{q[0,i]:.4f},{q[1,i]:.4f}]' for i,c in enumerate(C1)))
for k in 'BC':
    e=[tab[n,k][0][:7]-tab[n,'A'][0][:7] for n in 'TC']; b=[tab[n,k][1][:,:7]-tab[n,'A'][1][:,:7] for n in 'TC']; q=ci(b[0]-b[1])
    print('DiD',k,'  '.join(f'{c} {(e[0]-e[1])[i]:.4f}[{q[0,i]:.4f},{q[1,i]:.4f}]' for i,c in enumerate(C1)))
b=tab['T','B'][1]; e=tab['T','B'][0]; t=e[3]+e[4]-e[2]; print('overid dN+dB-G',round(t,5),ci(b[:,3]+b[:,4]-b[:,2]).round(5))
print('common part: -a-dN',-e[0]-e[3],ci(-b[:,0]-b[:,3]).round(4))
fA,fB=tab['T','A'],tab['T','B']; print('futures change',fB[0][7]-fA[0][7],ci(fB[1][:,7]-fA[1][:,7]).round(4))
# placebo: every 85-day window in the 512 pre days, DiD vs rest of pre
def plac(col,n=85):
    A,B=S[S.R=='A'],S0[S0.R=='A']; o=[]
    for i in range(0,len(A)-n+1):
        f=lambda s:(s[col].iloc[i:i+n].sum()/s.v.iloc[i:i+n].sum())-(s[col].drop(s.index[i:i+n]).sum()/s.v.drop(s.index[i:i+n]).sum())
        o.append(f(A)-f(B))
    return np.array(o)
real={c:((tab['T','B'][0]-tab['T','A'][0][:8])[C1.index(c)]-(tab['C','B'][0]-tab['C','A'][0])[C1.index(c)]) for c in('a','G','dN')}
for c in real: p=plac(c); print('placebo',c,'real %.4f'%real[c],'min %.4f max %.4f n %d'%(p.min(),p.max(),len(p)))
# robustness for B
def one(ids,mask=None,cap=.12,cid=CT,sc=False):
    s=daily(ids,None,cap); 
    if mask is not None: s=s[mask(s.index)]
    r=[bs(s[s.R==k],['a','G','dN'],2000) for k in 'AB']; return r[1][0],ci(r[1][1]),r[0][0]
B0=S[S.R=='B']; top=B0.G.sort_values(ascending=False); print('top G days',top.head(8).round(6).to_dict(),'share of G in top 5 days',top.head(5).sum()/top.sum())
topd=set(top.index[:5])
exm=F.groupby('exp').size().index; mexp=pd.DatetimeIndex(pd.to_datetime(sorted(exm)))
R_={'baseline':(TR,None,.12),'drop first 10 days':(TR,lambda i:(i<T1)|(i>=dates[dates>=T1][10]),.12),'drop 5 noisiest days':(TR,lambda i:~i.isin(topd),.12),
 'drop monthly expiry days':(TR,lambda i:~i.isin(mexp),.12),'drop Tue and Thu':(TR,lambda i:~i.dayofweek.isin([1,3]),.12),'5% return cap':(TR,None,.05),'20% return cap':(TR,None,.20),
 'Aug-Sep only':(TR,lambda i:(i<T1)|(i<'2026-10-01'),.12),'Oct-4 Dec only':(TR,lambda i:(i<T1)|(i>='2026-10-01'),.12)}
tv=pre['median'][TR].sort_values(); q3=len(TR)//3
for j,nm in enumerate(('low turnover third','middle third','high turnover third')): R_[nm]=(list(tv.index[j*q3:(j+1)*q3 if j<2 else None]),None,.12)
RT=[]
for k,(i,m_,c) in R_.items():
    e,q,a0=one(i,m_,c); RT.append((k,len(i),*e,*q[:,0],*q[:,2],a0[0],a0[2])); print(k,len(i),'a %.4f [%.3f,%.3f] G %.4f dN %.4f [%.3f,%.3f] pre a %.4f dN %.4f'%(e[0],*q[:,0],e[1],e[2],*q[:,2],a0[0],a0[2]))
# market-wide gap
for nm,ids in(('T',TR),('C',CT)):
    g=(PV['NSE']['c'][ids]-PV['BSE']['c'][ids]); g=g.where(g.abs()<.05).mean(1)*1e4; print(nm,'sd of average gap bp',g.groupby(reg(g.index)).std().round(2).to_dict())

# ---- First forecast rule: scaling the final forecast (Section 6.2, last paragraph) ----
from scipy.optimize import minimize
def lret(ids,cap=.12):
    x=PV['NSE']['c'][ids]-PV['NSE']['pc'][ids]; return x.where(x.abs()<cap)
def garch_v(E):  # variance-targeted GARCH(1,1) per stock, estimated on pre-August data only, then filtered
    X=E.fillna(0).values; n0=(E.index<T1).sum(); T,Nn=X.shape; V=np.empty((T,Nn)); s2=X[:n0].var(0)
    grid=[(a,b) for a in(.02,.04,.06,.08,.1,.14,.2) for b in(.5,.6,.7,.8,.85,.9,.93,.96) if a+b<.995]
    best=np.full(Nn,np.inf); BV=np.zeros((T,Nn)); PRM=np.zeros((Nn,2))
    for a,b in grid:
        v=s2.copy(); W=np.empty((T,Nn))
        for t in range(T): W[t]=v; v=s2*(1-a-b)+a*X[t]**2+b*v
        ll=(np.log(W[:n0])+X[:n0]**2/W[:n0]).sum(0); m=ll<best; best[m]=ll[m]; BV[:,m]=W[:,m]; PRM[m]=(a,b)
    return pd.DataFrame(BV,E.index,E.columns),PRM,s2
def ewma(E,l):
    X=E.values**2; v=np.nanmean(X[:250],0); W=np.empty_like(X)
    for t in range(len(X)):
        W[t]=v; x=X[t]; v=np.where(np.isnan(x),v,l*v+(1-l)*np.nan_to_num(x))
    return pd.DataFrame(W,E.index,E.columns)   # starting value: mean of the first 250 days
def rho_rt(s,col,start=T1,mn=15):
    # real-time pooled share from pairs fully observed by the end of day t-1 since the reform
    z=s[s.index>=start]; num=(z[col]*(-1 if col=='dN' else 1)).cumsum(); den=z.v.cumsum(); r=(num/den); r[np.arange(len(r))<mn]=np.nan
    return r
def study(ids,S_,name,raw=False,hs=(1,5,10)):
    E=lret(ids); E=E if raw else E.sub(E.mean(1),axis=0)
    mods={'EWMA(0.94)':ewma(E,.94),'EWMA(0.995)':ewma(E,.995)}; g,pr,s2=garch_v(E); mods['GARCH']=g
    pers=pr.sum(1); out=[]
    r_a=rho_rt(S_,'a').reindex(dates).ffill().shift(2); r_d=rho_rt(S_,'dN').reindex(dates).ffill().shift(2)
    for h in hs:
        # forecast origin: end of day t-1 ; target sum r_t..r_{t+h-1}
        tgt=E.rolling(h,min_periods=h).sum().shift(-(h-1))
        for mn,V in mods.items():
            if mn=='GARCH': 
                k=(1-pers**h)/(1-pers); base=V.mul(k,axis=1).add(s2*(h-k),axis=1); 
            else: base=h*V
            R0=np.sqrt(base); zp=(tgt/R0)[(E.index<T1)&(np.arange(len(E))>=120)]
            zp=zp.iloc[:len(zp)-h+1]   # calibration ends before the reform
            cal=(zp**2).stack().mean(); q={p:np.nanquantile(zp.values,p) for p in(.01,.05)}
            for cn,r in(('standard',None),('corrected (long-run)',r_a),('corrected (twin bound)',r_d)):
                f=base*cal if r is None else base.mul((h+2*(h-1)*r)/h,axis=0)*cal
                for t0 in E.index[(E.index>=T1)]:
                    if pd.isna(r_a.get(t0)): continue
                    y=tgt.loc[t0]; ff=f.loc[t0]; ok=y.notna()&(ff>0)
                    if ok.sum()<50: continue
                    y,ff=y[ok],ff[ok]; x=y**2/ff; sd=np.sqrt(ff/cal)
                    out.append((name,h,mn,cn,t0,(x-np.log(x.clip(1e-8))-1).mean(),(np.log(ff)+x).mean(),x.mean(),(y<q[.01]*sd).mean(),(y<q[.05]*sd).mean(),
                       *[((p-(y<q[p]*sd))*(y-q[p]*sd)).mean()*100 for p in(.01,.05)]))
    return pd.DataFrame(out,columns=['grp','h','model','ver','t','q0','qlike','ratio','x1','x5','tick1','tick5'])
O=pd.concat([study(TR,S,'auction'),study(CT,S0,'control')]); 
print('eval days',O.t.nunique(),O.t.min(),O.t.max())
print(O.groupby(['grp','h','model','ver'])[['qlike','ratio','x1','x5','tick1','tick5']].mean().round(4).to_string())
def dm(o,col,h,L=10,nb=4000):
    a=o[o.ver=='standard'].set_index('t')[col]; r={}
    for v in('corrected (long-run)','corrected (twin bound)'):
        d=(o[o.ver==v].set_index('t')[col]-a).values; n=len(d); k=int(np.ceil(n/L)); ix=((rng.integers(0,n,(nb,k))[:,:,None]+np.arange(L))%n).reshape(nb,-1)[:,:n]
        r[v]=(d.mean().round(5),np.percentile(d[ix].mean(1),[2.5,97.5]).round(5))
    return r
for g in('auction','control'):
    for h in(5,10):
        for m in('EWMA(0.94)','GARCH'):
            o=O[(O.grp==g)&(O.h==h)&(O.model==m)]; print(g,h,m,'QLIKE',dm(o,'qlike',h),'tick1',dm(o,'tick1',h))

# ---- First rule, all models; variance ratios ----
print('first valid dates', lret(TR).notna().idxmax().value_counts().head(4).to_dict(), 'nan share', lret(TR).isna().mean().max())
for g in('auction','control'):
    for h in(5,10):
        for m in('EWMA(0.94)','EWMA(0.995)','GARCH'):
            o=O[(O.grp==g)&(O.h==h)&(O.model==m)]; r1=dm(o,'qlike',h); r2=dm(o,'tick1',h)
            print(g,h,m,{k:(float(v[0]),v[1].tolist()) for k,v in r1.items()},'| tick1',{k:(float(v[0]),v[1].tolist()) for k,v in r2.items()})
# variance ratios of idiosyncratic returns, overlapping, by regime
def vr(ids,h):
    E=lret(ids); E=E.sub(E.mean(1),axis=0); H_=E.rolling(h,min_periods=h).sum(); R=pd.Series(reg(E.index),E.index); o={}
    for k in 'AB':
        i=np.where(R==k)[0]; i2=i[h-1:]; o[k]=np.nansum(H_.values[i2]**2)/np.isfinite(H_.values[i2]).sum()/(np.nansum(E.values[i]**2)/np.isfinite(E.values[i]).sum())/h
    return o
for h in(2,5,10): print('VR',h,'auction',vr(TR,h),'control',vr(CT,h))

# ---- Input-level correction, simulation, margins (Sections 4 and 6) ----
def filt(X,s2,kind,prm,V0):   # generic recursion on squared inputs
    W=np.empty_like(X); v=V0.copy()
    for t in range(len(X)):
        W[t]=v; x=X[t]
        nv=(prm*v+(1-prm)*np.nan_to_num(x)) if kind=='ewma' else (s2*(1-prm[:,0]-prm[:,1])+prm[:,0]*np.nan_to_num(x)+prm[:,1]*v)
        v=np.where(np.isnan(x),v,nv)
    return W
def study2(ids,S_,name,hs=(1,5,10),raw=False,mult=1.0):
    E=lret(ids); E=E.sub(E.mean(1),axis=0) if not raw else E
    X=E.values**2; _,pr,s2=garch_v(E); V0=np.nanmean(X[:250],0); out=[]; n0=(E.index<T1).sum()
    rr={'long-run':rho_rt(S_,'a').reindex(dates).ffill().shift(2).fillna(0).clip(-.45,.2).values,'twin bound':rho_rt(S_,'dN').reindex(dates).ffill().shift(2).fillna(0).clip(-.45,.2).values}
    first=E.index[(E.index>=T1)][17]; pers=pr.sum(1)
    for mn,(kd,p) in {'EWMA(0.94)':('ewma',.94),'EWMA(0.995)':('ewma',.995),'GARCH(1,1)':('g',pr)}.items():
        I=s2 if kd=='g' else V0; VV={'standard':(filt(X,s2,kd,p,I),np.zeros(len(E)))}
        for k,r in rr.items(): VV[k]=(filt(X*(1+2*r)[:,None],s2,kd,p,I),r)
        for h in hs:
            tgt=E.rolling(h,min_periods=h).sum().shift(-(h-1)).values
            def base(V): 
                if kd!='g': return h*V
                kk=(1-pers**h)/(1-pers); return V*kk+s2*(h-kk)
            z=tgt/np.sqrt(base(VV['standard'][0])); zp=z[120:n0-h+1]; cal=np.nanmean(zp**2); q={a:np.nanquantile(zp,a) for a in(.01,.05)}
            for k,(V,r) in VV.items():
                f=base(V)+V*((1/(1+2*r)-1)[:,None])
                for t in range(list(E.index).index(first),len(E)):
                    y,ff=tgt[t],f[t]; ok=np.isfinite(y)&(ff>0)
                    if ok.sum()<50: continue
                    y,ff=y[ok],ff[ok]; sd=np.sqrt(ff); x=y**2/(ff*cal)
                    out.append((name,h,mn,k,E.index[t],(np.log(ff)+x).mean(),x.mean(),(y<q[.01]*sd).mean(),(y<q[.05]*sd).mean(),*[((a-(y<q[a]*sd))*(y-q[a]*sd)).mean()*100 for a in(.01,.05)]))
    return pd.DataFrame(out,columns=['grp','h','model','ver','t','qlike','ratio','x1','x5','tick1','tick5'])
O2=pd.concat([study2(TR,S,'auction'),study2(CT,S0,'control')])
print(O2.t.nunique(),O2.t.min()); M2=O2.groupby(['grp','h','model','ver'])[['qlike','ratio','x1','x5','tick1','tick5']].mean(); print(M2.round(4).to_string())
def dm2(o,col,L=10,nb=5000):
    a=o[o.ver=='standard'].set_index('t')[col]; r={}
    for v in('long-run','twin bound'):
        d=(o[o.ver==v].set_index('t')[col]-a).values; n=len(d); k=int(np.ceil(n/L)); ix=((rng.integers(0,n,(nb,k))[:,:,None]+np.arange(L))%n).reshape(nb,-1)[:,:n]
        r[v]=[round(100*d.mean()/abs(a.mean()),3)]+(100*np.percentile(d[ix].mean(1),[2.5,97.5])/abs(a.mean())).round(3).tolist()
    return r
DMT={}
for g in('auction','control'):
    for h in(1,5,10):
        for m in('EWMA(0.94)','EWMA(0.995)','GARCH(1,1)'):
            o=O2[(O2.grp==g)&(O2.h==h)&(O2.model==m)]; DMT[g,h,m]=(dm2(o,'qlike'),dm2(o,'tick1'),dm2(o,'tick5')); print(g,h,m,'QLIKE%',DMT[g,h,m][0],'tick1%',DMT[g,h,m][1])
# simulation
def simS(T=85,N=193,sN=.31,sB=.28,rho=.6,gam=0.,mom=0.,seed=None):
    r_=np.random.default_rng(seed); t5=lambda s:r_.standard_t(5,s)/np.sqrt(5/3)
    vt=np.exp(.35*r_.normal(size=(T+2,1))); dx=t5((T+2,N))*vt/np.sqrt(np.exp(2*.35**2)); 
    if mom: dx[1:]=dx[1:]+mom*dx[:-1]
    ev=np.exp(.6*r_.normal(size=(T+2,1)))/np.exp(.6**2); c=r_.normal(size=(T+2,N))*ev
    u=gam*dx+sN*(np.sqrt(rho)*c+np.sqrt(1-rho)*r_.normal(size=(T+2,N))*ev); w=gam*dx+sB*(np.sqrt(rho)*c+np.sqrt(1-rho)*r_.normal(size=(T+2,N))*ev)
    x=np.cumsum(dx,0); yn,yb=x+u,x+w; n=np.diff(yn,axis=0); b=np.diff(yb,axis=0); g=(yn-yb)[1:]
    return pd.DataFrame({'v':(n[:-1]**2).mean(1),'a':(n[:-1]*n[1:]).mean(1),'G':(g[:-1]**2).mean(1),'dN':-(g[:-1]*n[1:]).mean(1),'dB':(g[:-1]*b[1:]).mean(1)})
rows=[]
for nm,kw in {'baseline':{},'pressure correlated with news':{'gam':.05},'momentum in true returns':{'mom':.05}}.items():
    big=pd.concat([simS(T=2000,seed=9000+i,**kw) for i in range(8)]); tru={c:big[c].sum()/big.v.sum() for c in('a','G','dN','dB')}
    cov_={c:0 for c in('a','dN')}; est=[]
    for i in range(400):
        s=simS(seed=i,**kw); e,b=bs(s,['a','dN'],600); q=ci(b); est.append(e)
        for j,c in enumerate(('a','dN')): cov_[c]+=(q[0,j]<=tru[c]<=q[1,j])/400
    rows.append((nm,tru['a'],np.mean(est,0)[0],cov_['a'],tru['dN'],np.mean(est,0)[1],cov_['dN'],tru['dN']+tru['dB']-tru['G'])); print(rows[-1])
# implied long-run variance check: V(1+2a)=true var of dx
b=pd.concat([simS(T=4000,seed=77+i,gam=.05) for i in range(6)]); print('sigma2 recovered (truth 1):',b.v.mean()+2*b.a.mean())
# margin illustration: 6-sigma, lambda .995, raw returns, floor 9%
E=lret(TR); X=E.values**2; V0=np.nanmean(X[:250],0); Es=E.sub(E.mean(1),axis=0)
nb_=S.reindex(dates); add={k:-2*(nb_[k].where(nb_.R!='A')*(1 if k=='a' else -1)).sum()/nb_.v.where(nb_.R!='A').sum() for k in('a','dN')}
W=filt(X,V0,'ewma',.995,V0)[-1]; W94=filt(X,V0,'ewma',.94,V0)[-1]
for k in add:
    Xc=np.where((dates>=T1)[:,None],X-add[k]*Es.values**2,X)
    for l,w0 in((.995,W),(.94,W94)):
        w=filt(Xc,V0,'ewma',l,V0)[-1]; m0,m1=600*np.sqrt(w0),600*np.sqrt(w); print(k,'noise share',round(add[k],4),'lam',l,'median 6sigma % std',np.median(m0).round(2),'overstatement pp',np.median(m0-m1).round(2),'rel %',(100*np.median(m0/m1-1)).round(2),'above 9% floor',(m0>9).mean().round(2))

# ---- Open-to-open returns, averaged close, December redesign ----
def acf_o(ids):
    x=PV['NSE']['o'][ids]; cp=PV['NSE']['c'][ids]; pc=PV['NSE']['pc'][ids]
    # open-to-open = (close_t - open_t) + (open_{t+1} - prevclose_{t+1}); uses exchange-adjusted overnight move
    r=(cp-x).shift(1)+(x-pc); r=r.where(r.abs()<.12); r=r.sub(r.mean(1),axis=0)
    s=pd.DataFrame({'v':(r**2).mean(1),'a':(r*r.shift(-1)).mean(1)}); s['R']=reg(s.index); return s[s.R.values==np.array(list(s.R[1:])+['x'])]
oT,oC=acf_o(TR),acf_o(CT)
for nm,s in(('T',oT),('C',oC)):
    for k in 'AB': e,b=bs(s[s.R==k],['a']); print('open-to-open',nm,k,e.round(4),ci(b).ravel().round(4))
# averaged close, weight w on NSE
def avgc(ids,w):
    r,g,gd=panel(ids); m=w*r['NSE']+(1-w)*r['BSE']; s=pd.DataFrame({'v':(r['NSE']**2).mean(1),'a':(m*m.shift(-1)).mean(1),'aN':(r['NSE']*r['NSE'].shift(-1)).mean(1),'vm':(m**2).mean(1)}); s['R']=reg(s.index); return s[s.R.values==np.array(list(s.R[1:])+['x'])]
dd=S[S.R=='B']; wopt=dd.dB.sum()/(dd.dN.sum()+dd.dB.sum()); print('optimal NSE weight',wopt)
e,b=bs(dd,['dN','dB']); print('weight ci',np.percentile(b[:,1]/(b.sum(1)),[2.5,97.5]))
for w in(.5,):
    s=avgc(TR,w); z=s[s.R=='B']; e,b=bs(z,['a','aN','vm']); print('avg close w',w,'a',e.round(4),ci(b).round(4).tolist(),'change',(e[0]-e[1]).round(4),ci(b[:,0]-b[:,1]).round(4),'reduction %',round(100*(1-e[0]/e[1]),1),np.percentile(100*(1-b[:,0]/b[:,1]),[2.5,97.5]).round(1))
# C versus late B
late=S[(S.R=='B')&(S.index>='2026-10-01')]; cc=S[S.R=='C']
el,bl=bs(late,['a','G','dN','dB']); ec,bc=bs(cc,['a','G','dN','dB']); print('late B',el.round(4),'C',ec.round(4),'diff',(ec-el).round(4),ci(bc-bl).round(4).tolist(), len(late),len(cc))
e1,b1=bs(S[(S.R=='B')&(S.index<'2026-10-01')],['a','G','dN','dB']); print('early B',e1.round(4),'late-early',(el-e1).round(4),ci(bl-b1).round(4).tolist())
# overstated volatility
for k,(e,b) in {'B':tab['T','B'],'C':tab['T','C'],'late':(np.r_[el[0],0,0,el[2]],np.c_[bl[:,0],bl[:,0]*0,bl[:,0]*0,bl[:,2]])}.items():
    f=lambda x:100*(1/np.sqrt(1-2*x)-1); print(k,'vol overstatement long-run %.1f'%f(-e[0]),ci(f(-b[:,0])).round(1),'twin bound %.1f'%f(e[3]),ci(f(b[:,3])).round(1))
print('stationary: DiD a excl window; block sensitivity:',{L:ci(bs(dd,['a','dN'],4000,L)[1]).round(3).tolist() for L in(1,5,10,20)})
print('turnover share of BSE, treated',(PV['BSE']['tv'][TR].sum(1)/(PV['BSE']['tv'][TR].sum(1)+PV['NSE']['tv'][TR].sum(1))).groupby(reg(dates)).mean().round(3).to_dict())
print('treated last==close share B',float((PV['NSE']['last'][TR][(dates>=T1)&(dates<T2)]-PV['NSE']['c'][TR][(dates>=T1)&(dates<T2)]).abs().lt(1e-9).values.mean()),'A',float((PV['NSE']['last'][TR][dates<T1]-PV['NSE']['c'][TR][dates<T1]).abs().lt(1e-9).values.mean()),'control B',float((PV['NSE']['last'][CT][(dates>=T1)&(dates<T2)]-PV['NSE']['c'][CT][(dates>=T1)&(dates<T2)]).abs().lt(1e-9).values.mean()))
print('n B raw days',((dates>=T1)&(dates<T2)).sum(),'C',(dates>=T2).sum(),'A',(dates<T1).sum())
