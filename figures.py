"""Draws the three figures of the paper into fig/."""
from panels import *
import os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as md
os.makedirs('fig',exist_ok=True); rng=np.random.default_rng(5)
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'axes.linewidth':.7})
TC,CC='#B5432A','#3F6485'
let=lambda a,s:a.text(-.16,1.04,s,transform=a.transAxes,fontweight='bold',fontsize=10)
def ixs(n,L=5,nb=4000): k=int(np.ceil(n/L)); return ((rng.integers(0,n,(nb,k))[:,:,None]+np.arange(L))%n).reshape(nb,-1)[:,:n]
S,S0=daily(TR),daily(CT)
# Figure 1
fig,ax=plt.subplots(1,2,figsize=(6.2,2.5),layout='constrained'); w='2026-04-01'
gap=lambda i:((PV['NSE']['c'][i]-PV['BSE']['c'][i]).abs().median(axis=1)*1e4)[w:]
ax[0].plot(gap(TR),color=TC,lw=1.3,label='Auction stocks'); ax[0].plot(gap(CT),color=CC,lw=1,ls='--',label='Control stocks'); ax[0].set_ylim(0,75); ax[0].set_ylabel('Median NSE–BSE gap (bp)'); ax[0].legend(loc='upper left',handlelength=1.5,borderaxespad=0)
f=lambda s:(s.groupby(s.index.to_period('M')).a.sum()/s.groupby(s.index.to_period('M')).v.sum()).iloc[-15:]
for s,c,m,ls in((S,TC,'o','-'),(S0,CC,'s','--')): z=f(s); ax[1].plot(z.index.to_timestamp()+pd.Timedelta(days=14),z.values,color=c,marker=m,ms=3,lw=1.1,ls=ls)
ax[1].axhline(0,color='#BBBBBB',lw=.7); ax[1].set_ylabel('Autocovariance / variance')
for a,i in zip(ax,(2,4)):
    a.xaxis.set_major_locator(md.MonthLocator(interval=i)); a.xaxis.set_major_formatter(md.DateFormatter('%b %y')); [a.axvline(t,color='#999999',lw=.8,ls=':') for t in(T1,T2)]
let(ax[0],'a'); let(ax[1],'b'); fig.savefig('fig/f1.pdf'); fig.savefig('fig/f1.png',dpi=150)
# Figure 2
def plac(col,n=85):
    A,B=S[S.R=='A'],S0[S0.R=='A']; q=lambda s,i:s[col].iloc[i:i+n].sum()/s.v.iloc[i:i+n].sum()-s[col].drop(s.index[i:i+n]).sum()/s.v.drop(s.index[i:i+n]).sum()
    return 100*np.array([q(A,i)-q(B,i) for i in range(len(A)-n+1)])
sh=lambda s,k,c:s[s.R==k][c].sum()/s[s.R==k].v.sum()
fig,ax=plt.subplots(1,2,figsize=(6.2,2.2),layout='constrained')
for a,c,l,ha,dx in((ax[0],'a','Change in autocovariance share (points)','left',.2),(ax[1],'dN','Change in twin-close noise share (points)','right',-.05)):
    real=100*((sh(S,'B',c)-sh(S,'A',c))-(sh(S0,'B',c)-sh(S0,'A',c))); a.hist(plac(c),25,color='#A9B4BF'); a.axvline(real,color=TC,lw=1.5); a.text(real+dx,a.get_ylim()[1]*.85,'3 August',color=TC,ha=ha,fontsize=7.5); a.set_xlabel(l); a.set_ylabel('Pretend windows')
let(ax[0],'a'); let(ax[1],'b'); fig.savefig('fig/f2.pdf'); fig.savefig('fig/f2.png',dpi=150)
# Figure 3
fig,ax=plt.subplots(1,2,figsize=(6.2,2.5),layout='constrained')
for ids,c,m,lab,dx in((TR,TC,'o','Auction stocks',-.08),(CT,CC,'s','Control stocks',.08)):
    r,g,gd=panel(ids); n1=r['NSE'].shift(-1); k=(gd.index>=T1)&(gd.index<'2026-12-04'); q=gd[k].rank(axis=1,pct=True)
    s=pd.DataFrame({j:n1[k].where((q>(j-1)/5)&(q<=j/5)).mean(axis=1) for j in range(1,6)})*1e4; ci=np.percentile(s.values[ixs(len(s))].mean(1),[2.5,97.5],axis=0); e=s.mean().values
    print(lab,e.round(1),ci.round(1).tolist()); ax[0].errorbar(np.arange(1,6)+dx,e,[e-ci[0],ci[1]-e],color=c,marker=m,ms=4,lw=1,ls='-' if c==TC else '--',capsize=2,label=lab)
ax[0].axhline(0,color='#BBBBBB',lw=.7); ax[0].set_xlabel('Fifth of stocks by NSE–BSE gap (5 = NSE highest)'); ax[0].set_ylabel('Next-day return on NSE (bp)'); ax[0].legend(loc='upper right',borderaxespad=0); ax[0].set_ylim(-45,55)
P=pd.read_csv('data/portfolios.csv')
for kind,c,m,ls in(('Long-short',TC,'o','-'),('Long-only',CC,'s','--')):
    z=P[P.kind==kind]; ax[1].errorbar(z['size']*(1.03 if c==TC else .97),z.dN,[z.dN-z.lo,z.hi-z.dN],color=c,marker=m,ms=4,lw=1,ls=ls,capsize=2,label=kind)
ax[1].set_xscale('log'); ax[1].set_xticks([1,5,10,25,50],['1','5','10','25','50']); ax[1].minorticks_off(); ax[1].axhline(0,color='#BBBBBB',lw=.7); ax[1].set_xlabel('Stocks held (on each side if long-short)'); ax[1].set_ylabel('Twin-close share (%)'); ax[1].legend(loc='lower left',borderaxespad=0); ax[1].set_ylim(-3.2,6)
let(ax[0],'a'); let(ax[1],'b'); fig.savefig('fig/f3.pdf'); fig.savefig('fig/f3.png',dpi=150)
