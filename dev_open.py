"""Development run for the twin-price model on opening prices, July 2024 onward: fit to Dec 2025, evaluate 2026. Used to fix the model."""
from panels import *
from twin_model import *
import sys
ids=TR+CT; cap=.12
def opn(ex): p=PV[ex]; r=(p['o'][ids]-p['pc'][ids])+(p['c'][ids]-p['o'][ids]).shift(1); return r.where(r.abs()<cap)
n,b=opn('NSE'),opn('BSE'); g=PV['BSE']['o'][ids]-PV['NSE']['o'][ids]; g=g.where(g.abs()<.05); p=PV['NSE']; ok=n.notna()&b.notna()&g.notna(); n,b,g=[z.where(ok).sub(z.where(ok).mean(axis=1),axis=0).values for z in(n,b,g)]
# range of the open-to-open day: yesterday's session range plus the overnight move
o_,h_,l_,c_=[p[k][ids] for k in('o','h','l','c')]; gk=(.5*(h_-l_)**2-(2*np.log(2)-1)*(c_-o_)**2).shift(1)+(o_-p['pc'][ids])**2; gk=gk.where(gk<cap**2).clip(lower=1e-8).values
tr=np.asarray(dates<'2026-01-01'); ev=~tr
for nm,r,q,gg in(('BSE open',b,n,g),('NSE open',n,b,-g)):
    print(nm,'shares',np.round(shares(r,q,tr),4)); s=score(forecasts(r,q,gg,gk,tr),r,tr,ev); print(s.groupby(['h','model'])[['ratio','qlike','x0.01','q0.01','q0.025','fz','se','y2']].mean().assign(R2=lambda z:100*(1-z.se/z.y2)).drop(columns=['se','y2']).round(4).to_string())
