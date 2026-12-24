"""Second-round tests: Holm-adjusted primary tests, model confidence set, gap predictability, portfolios, rupee stakes, index days."""
from panels import *
import pickle, glob
from concurrent.futures import ThreadPoolExecutor
rng=np.random.default_rng(20261225)
A,C,C_,wT,wC=pickle.load(open('data/fc.pkl','rb'))
def ixs(n,L=10,nb=10000): k=int(np.ceil(n/L)); return ((rng.integers(0,n,(nb,k))[:,:,None]+np.arange(L))%n).reshape(nb,-1)[:,:n]
def ser(X,h,m,c,frm=None):
    z=X[(X.h==h)&(X.model==m)][c]; return z if frm is None else z[z.index>=frm]
def dl(X,h,m1,m0,c,L=10,frm=None):
    a,b=ser(X,h,m1,c,frm),ser(X,h,m0,c,frm); d=(a-b).values; s=d[ixs(len(d),max(L,h))].mean(1); t=d.mean()
    return dict(diff=t,pct=100*t/abs(b.mean()),lo=100*np.percentile(s,2.5)/abs(b.mean()),hi=100*np.percentile(s,97.5)/abs(b.mean()),p=(1+(s-t<=t).sum())/(len(s)+1),n=len(d))
def r2(X,m,frm=None,h=1,to=None,L=10):
    a,b=ser(X,h,m,'mse',frm),ser(X,h,m,'y2',frm); 
    if to is not None: a,b=a[a.index<to],b[b.index<to]
    a,b=a.values,b.values; ix=ixs(len(a),L); z=1-a[ix].sum(1)/b[ix].sum(1); t=1-a.sum()/b.sum()
    return 100*t,*(100*np.percentile(z,[2.5,97.5])),(1+(z-t>=t).sum())/(len(z)+1),len(a)
f=lambda d:'%.3f%% [%.3f, %.3f] p=%.4f n=%d'%(d['pct'],d['lo'],d['hi'],d['p'],d['n'])
T='Twin-close filter(0.94)'; SG='Single-close filter(0.94)'; E='EWMA(0.94)'
p1=r2(A,T); P=[('P1 next-day R2',p1[3]),('P2 VaR99 5d v EWMA',(d2:=dl(A,5,T,E,'q0.01'))['p']),('P3 VaR99 5d v single',(d3:=dl(A,5,T,SG,'q0.01'))['p']),('P4 FZ0 5d v EWMA',(d4:=dl(A,5,T,E,'fz0.025'))['p'])]
print('P1',p1); print('P2',f(d2)); print('P3',f(d3)); print('P4',f(d4))
o=sorted(P,key=lambda x:x[1]); run=0
for i,(k,p) in enumerate(o): run=max(run,min(1,p*(4-i))); print('Holm',k,'raw %.4f adj %.4f'%(p,run))
print('\nR2 variants'); 
for nm,X in(('auction',A),('control, own shares',C),('control, auction shares',C_)):
    for m in(T,SG,'MA(1)-GARCH'): print(nm,m,'all',np.round(r2(X,m),4),'Oct on',np.round(r2(X,m,'2026-10-01'),4),'Dec 7 on',np.round(r2(X,m,'2026-12-07',L=5),4))
a,b=ser(A,1,T,'mse').values,ser(A,1,SG,'mse').values; y=ser(A,1,T,'y2').values; ix=ixs(len(a)); print('twin minus single R2 pts',100*(b-a).sum()/y.sum(),100*np.percentile((b-a)[ix].sum(1)/y[ix].sum(1),[2.5,97.5]))
print('\nLoss differences in % (negative favours first)')
for h in(1,5,10):
    for c in('qlike','q0.01','q0.05','fz0.025'):
        for m1,m0 in((T,E),(T,SG),(T,'MA(1)-GARCH'),(T,'GARCH'),('Twin-close filter(0.97)','EWMA(0.97)'),('Twin-close filter(0.995)','EWMA(0.995)'),('Twin-close filter(0.995)','MA(1)-GARCH'),('Twin-close filter(0.97)','GARCH'),('Twin-close filter(0.97)','Single-close filter(0.97)')): print(h,c,m1,'v',m0,f(dl(A,h,m1,m0,c)))
print('\nOct on'); 
for h in(1,5): 
    for c in('qlike','q0.01','fz0.025'): print(h,c,f(dl(A,h,T,E,c,frm='2026-10-01')))
def mcs(X,h,c,al=.10,L=10):
    Y=X[X.h==h].pivot_table(index=X[X.h==h].index,columns='model',values=c); Y=Y.drop(columns=[k for k in Y if 'no mean' in k]); ix=ixs(len(Y),max(L,h),3000); V=Y.values; S=list(range(V.shape[1])); pv={}; pm=0
    B=V[ix].mean(1); mu=V.mean(0)
    while len(S)>1:
        d=mu[S]-mu[S].mean(); b=B[:,S]-B[:,S].mean(1,keepdims=True)-d; se=b.std(0); t=d/se; p=((b/se).max(1)>=t.max()).mean(); pm=max(pm,p); w=int(np.argmax(t)); pv[Y.columns[S[w]]]=pm; S.pop(w)
    pv[Y.columns[S[0]]]=1.; return pd.Series(pv)
print('\nMCS p-values (in the 90% set if >=0.10)')
print(pd.DataFrame({(h,c):mcs(A,h,c) for h in(1,5,10) for c in('qlike','q0.01','q0.05','fz0.025')}).round(3).to_string())
# S4 slope of next-day NSE return on gap
print('\nSlope of next-day NSE return on today\'s NSE-BSE gap')
def slope(ids,lo,hi,L=5):
    r,g,gd=panel(ids); n1=r['NSE'].shift(-1); ok=(gd.index>=lo)&(gd.index<hi); x=gd[ok]; y=n1[ok]; k=x.notna()&y.notna(); xy=(x*y).where(k).sum(1).values; xx=(x**2).where(k).sum(1).values; yy=(y**2).where(k).sum(1).values
    ix=ixs(len(xy),L); z=xy[ix].sum(1)/xx[ix].sum(1); b=xy.sum()/xx.sum(); return 'b %.3f [%.3f, %.3f] R2 %.2f%% n %d'%(b,*np.percentile(z,[2.5,97.5]),100*b*xy.sum()/yy.sum(),len(xy))
for nm,ids in(('auction',TR),('control',CT)):
    for w,lo,hi in(('pre','2024-07-08','2026-07-31'),('Aug-4Dec','2026-08-03','2026-12-04'),('Aug-Sep','2026-08-03','2026-10-01'),('Oct-4Dec','2026-10-01','2026-12-04'),('Dec7 on','2026-12-07','2026-12-31')): print(nm,w,slope(ids,lo,hi))
# spread by gap quintile
r,g,gd=panel(TR); n1=r['NSE'].shift(-1); m=(gd.index>=T1)&(gd.index<'2026-12-04'); q=gd[m].rank(axis=1,pct=True); s=pd.DataFrame({j:n1[m].where((q>(j-1)/5)&(q<=j/5)).mean(1) for j in range(1,6)})*1e4; sp=(s[1]-s[5]).values; print('next-day bp by gap quintile',s.mean().round(1).to_dict(),'1-5',sp.mean().round(1),np.percentile(sp[ixs(len(sp),5)].mean(1),[2.5,97.5]).round(1))
# S5 portfolios, market not removed
print('\nPortfolios, raw returns')
nr=(PV['NSE']['c'][TR]-PV['NSE']['pc'][TR]); br=(PV['BSE']['c'][TR]-PV['BSE']['pc'][TR]); ok=(nr.abs()<.12)&(br.abs()<.12); gg=(PV['NSE']['c'][TR]-PV['BSE']['c'][TR]); ok&=gg.abs()<.05
nr,br,gg=[z.where(ok) for z in(nr,br,gg)]; R=pd.Series(reg(nr.index),nr.index)
tvw=PV['NSE']['tv'][TR].rolling(60,min_periods=20).median().shift(1)
def port(W):
    f=lambda z:(z.fillna(0).values@W if W.ndim==2 else None); return f(nr),f(br),f(gg)
def pm(N_,B_,G_,k,nb=4000):
    i=np.where(R.values==k)[0]; i=i[:-1] if k!='C' else i[:-1]; d=lambda z:z-z.mean(0); n,n1,b1,g=d(N_[i]),d(N_[i+1]),d(B_[i+1]),d(G_[i])
    c=[(n*n).mean(1),(n*n1).mean(1),-(g*n1).mean(1),(g*b1).mean(1),(g*g).mean(1)]; c=np.array(c).T; ix=ixs(len(c),5,nb); z=c[ix].sum(1); e=c.sum(0); return e[1:]/e[0],np.percentile(z[:,1:]/z[:,:1],[2.5,97.5],axis=0),(e[0]/len(c))**.5
Wt=(tvw.div(tvw.sum(1),axis=0)).fillna(0)
P_={'equal weight 193':tuple(z.fillna(0).mean(1).values[:,None] for z in(nr,br,gg)),'turnover weight 193':tuple((z.fillna(0)*Wt).sum(1).values[:,None] for z in(nr,br,gg))}
for sz in(1,5,10,25,50):
    W=np.zeros((len(TR),500)); 
    for j in range(500): W[rng.choice(len(TR),sz,False),j]=1/sz
    P_[f'random {sz}']=port(W); 
    W2=np.zeros((len(TR),500))
    if sz>1:
        for j in range(500): c=rng.permutation(len(TR))[:2*sz]; W2[c[:sz],j]=1/sz; W2[c[sz:],j]=-1/sz
        P_[f'long-short {sz}+{sz}']=port(W2)
PO=[]
for k,v in P_.items():
    for reg_ in 'AB':
        e,q,vol=pm(*v,reg_); print(k,reg_,'vol %.2f%%'%(100*vol),' '.join(f'{c} {100*e[i]:.2f} [{100*q[0,i]:.2f},{100*q[1,i]:.2f}]' for i,c in enumerate(('A','dN','dB','G'))))
        if reg_=='B' and k.split()[0] in('random','long-short'): PO.append(('Long-only' if k[0]=='r' else 'Long-short',int(k.split()[1].split('+')[0]),100*e[1],100*q[0,1],100*q[1,1]))
pd.DataFrame(PO,columns=['kind','size','dN','lo','hi']).to_csv('data/portfolios.csv',index=False)
# S6 rupee stakes
print('\nRupee gap on stock-futures open interest')
def oi(fn):
    x=pd.read_csv(fn,low_memory=False,usecols=['TradDt','FinInstrmTp','TckrSymb','XpryDt','OpnIntrst']); x=x[x.FinInstrmTp=='STF']; x['near']=x.XpryDt==x.TradDt; return x.groupby(['TradDt','TckrSymb','near']).OpnIntrst.sum().reset_index()
with ThreadPoolExecutor(4) as e: O=pd.concat(e.map(oi,[f for f in sorted(glob.glob('data/fut/*.csv')) if f[-12:-4]>='20260101']))
O['TradDt']=pd.to_datetime(O.TradDt); O['ISIN']=O.TckrSymb.map(sym)
cp=D[D.TradDt>='2026-01-01'].pivot_table(index=['TradDt','ISIN'],columns='ex',values='ClsPric').reset_index(); O=O.merge(cp,on=['TradDt','ISIN']); O['gap']=(O.NSE-O.BSE).abs()*O.OpnIntrst/1e7; O['val']=O.NSE*O.OpnIntrst/1e7; O=O[(O.NSE/O.BSE-1).abs()<.05]
allp=O.groupby('TradDt')[['gap','val']].sum(); allp['R']=reg(allp.index); print('all open positions, crore, mean per day\n',allp.groupby('R').mean().round(1)); print('median per day',allp.groupby('R').gap.median().round(1).to_dict()); print('on expiry days\n',O[O.near].groupby('TradDt')[['gap','val']].sum().round(1).to_string())
# exploratory: days with index flows
s=daily(TR); b=s[s.R=='B']; print('\nGap variance by day, top 12, as multiple of regime median\n',(b.G/b.G.median()).sort_values(ascending=False).head(12).round(1).to_string())
idx=pd.to_datetime(['2026-08-31','2026-09-04','2026-09-18','2026-09-29','2026-11-30']); i=b.index.isin(idx); print('index-flow days share of gap variance',b.G[i].sum()/b.G.sum(),'days',i.sum(),b.index[i])
# decay of gap variance
t=np.arange(len(b)); y=np.log(b.G.values); X=np.column_stack([np.ones(len(t)),t]); co=np.linalg.lstsq(X,y,rcond=None)[0]; z=[]
rs=y-X@co
for ix in ixs(len(t),10,4000): z.append(np.linalg.lstsq(X,X@co+rs[ix],rcond=None)[0][1])
print('log gap variance trend per day',co[1],np.percentile(z,[2.5,97.5]),'half-life days',np.log(.5)/co[1])
