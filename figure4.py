"""Draws Figure 4 (out-of-sample test on opening prices) from data/holdout.pkl and data/gain_by_year.csv."""
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'pdf.fonttype':42,'axes.linewidth':.7})
let=lambda a,s:a.text(-.16,1.04,s,transform=a.transAxes,fontweight='bold',fontsize=10)
X=pd.read_pickle('data/holdout.pkl'); Y=X[(X.target=='BSE open')&(X.h==1)].pivot(index='date',columns='model',values='fz'); z=Y.groupby(Y.index.year).mean(); T=z['Twin-price model']
fig,ax=plt.subplots(1,2,figsize=(6.2,2.6),layout='constrained')
for m,lab,c,k,ls in(('EWMA(0.995)','Slow EWMA','#3F6485','s','--'),('GARCH','GARCH','#7A7A7A','^','-.'),('HAR on range','Range regression','#B5432A','o','-'),('Same, no noise layer','Same, no noise layer','#222222','D',':')):
    ax[0].plot(z.index,100*(z[m]-T)/z[m].abs(),color=c,marker=k,ms=3.5,lw=1.1,ls=ls,label=lab)
ax[0].axhline(0,color='#BBBBBB',lw=.7); ax[0].set_ylim(-.3,14); ax[0].set_ylabel('Gain in FZ0 loss, BSE open (%)'); ax[0].set_xticks(range(2015,2025,2)); ax[0].legend(loc='upper left',borderaxespad=0,ncols=1,handlelength=2.4)
G=pd.read_csv('data/gain_by_year.csv')
for t,c,k in(('BSE open','#B5432A','o'),('NSE open','#3F6485','s')):
    g=G[G.target==t]; ax[1].scatter(g['own noise share %'],g.gain,color=c,marker=k,s=16,label=t,clip_on=False)
ax[1].axhline(0,color='#BBBBBB',lw=.7); ax[1].set_xlim(0,8); ax[1].set_xlabel('Twin-price noise share of the target (%)'); ax[1].set_ylabel('Gain from the noise layer (%)'); ax[1].legend(loc='upper left',borderaxespad=0,handletextpad=.2)
let(ax[0],'a'); let(ax[1],'b'); fig.savefig('fig/f4.pdf'); fig.savefig('fig/f4.png',dpi=150)
for m in z.columns: print(m,(100*(z[m]-T)/z[m].abs()).round(2).to_dict())
