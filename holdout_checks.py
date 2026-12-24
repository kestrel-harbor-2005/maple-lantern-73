"""Checks chosen after the planned holdout tests: liquidity groups, days when BSE opens inside the NSE day range, and calm years."""
import re,sys; sys.path.insert(0,'.')
from holdout import *
import holdout as H, inspect
D=load(); P,ix=panels(D); T='Twin-price model'; src=inspect.getsource(H.year)
for nm,sl in(('top 50','[:50]'),('rank 51 to 100','[50:100]'),('rank 101 to 200','[100:200]')):
    ns=dict(vars(H)); exec(src.replace('[:200]',sl),ns); Q=[ns['year'](P,ix,y) for y in range(2015,2025)]; X=pd.concat([q[0] for q in Q]); I=pd.DataFrame([i for q in Q for i in q[1]]); rng=np.random.default_rng(7)
    print(nm,'noise share BSE open %.1f, NSE open %.1f'%tuple(I.groupby(1)[4].mean()))
    for h in(1,5):
        Y=X[(X.target=='BSE open')&(X.h==h)].pivot(index='date',columns='model',values='fz')
        for m in('EWMA(0.995)','GARCH','HAR on range','Same, no noise layer'):
            d=(Y[T]-Y[m]).values; s=boot(d,20,rng); z=100/abs(Y[m].mean()); print('  h',h,m,'%.2f [%.2f, %.2f]'%(d.mean()*z,*np.percentile(s,[2.5,97.5])*z))
X=pd.read_pickle('data/holdout.pkl'); X=X[(X.target=='BSE open')&(X.date.dt.year!=2020)]
for h in(1,5):
    Y=X[X.h==h].pivot(index='date',columns='model',values='fz'); print('without 2020, h',h,{m:round(100*(Y[T]-Y[m]).mean()/abs(Y[m].mean()),2) for m in('EWMA(0.995)','GARCH','HAR on range','Same, no noise layer')})
o=P['BSE']['o']; hi,lo=P['NSE']['h'],P['NSE']['l']; k=o.notna()&hi.notna(); tv=P['NSE']['tv']; top=tv.rank(axis=1,ascending=False)<=200; k=k&top; print('BSE open inside the NSE day range, top 200: %.1f%%'%(100*((o<=hi)&(o>=lo)&k).sum().sum()/k.sum().sum()))
g=np.log(o/P['NSE']['o']).where(k); g=g.where(g.abs()<.05); print('gap: median absolute %.1f bp, sd %.1f bp, equal opens %.1f%%'%(1e4*g.abs().stack().median(),1e4*g.stack().std(),100*(g.stack()==0).mean()))
