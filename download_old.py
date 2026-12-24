"""Downloads NSE and BSE daily files, 1 Jan 2013 to 5 Jul 2024 (about 0.6 GB), into data/old."""
import urllib.request, urllib.error, datetime as dt, io, os, time, zipfile, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
os.makedirs('data/old',exist_ok=True); H={'User-Agent':'Mozilla/5.0','Accept':'*/*'}
def fetch(u):
    b=urllib.request.urlopen(urllib.request.Request(u,headers=H|{'Referer':'https://www.bseindia.com/' if 'bse' in u else 'https://www.nseindia.com/'}),timeout=40).read()
    if b[:2]!=b'PK': raise ValueError('not a zip')
    zipfile.ZipFile(io.BytesIO(b)).testzip(); return b
def job(a):
    ex,d=a; f=f'data/old/{ex}_{d:%Y%m%d}.zip'
    if os.path.exists(f): return ex,'ok'
    U=[f'https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{d:%b}/cm{d:%d%b%Y}bhav.csv.zip'.replace(d.strftime('%b'),d.strftime('%b').upper())] if ex=='NSE' else ([f'https://www.bseindia.com/download/BhavCopy/Equity/EQ_ISINCODE_{d:%d%m%y}.zip'] if d.year>=2016 else [])+[f'https://www.bseindia.com/download/BhavCopy/Equity/EQ{d:%d%m%y}_CSV.ZIP']
    r=''
    for u in U:
        for k in range(3):
            try: b=fetch(u); open(f,'wb').write(b); return ex,'ok'
            except ValueError: r='missing'; break
            except urllib.error.HTTPError as e:
                r=f'HTTP {e.code}'
                if e.code==404: break
            except Exception as e: r=type(e).__name__
            time.sleep(1+k)
    return ex,r
days=[d for i in range(4300) if (d:=dt.date(2013,1,1)+dt.timedelta(i))<=dt.date(2024,7,5) and d.weekday()<5]
if __name__=='__main__':
    t=time.time()
    with ThreadPoolExecutor(8) as e: r=list(e.map(job,[(x,d) for d in days for x in('NSE','BSE')]))
    print(len(days),Counter(r),round(time.time()-t),'s')
