import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from product import *
from relative_support import relative_grade
bands=read(root/'configs/relative_support.json')
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict
from functools import lru_cache
app=FastAPI(title='NEV Improve',version='2.0.4',docs_url=None,redoc_url=None)
d,m=load_all()
catalogue=catalog(d)
@lru_cache(maxsize=24)
def car(vid):
 if vid not in d.idmap:raise HTTPException(404,'车型版本不存在')
 i=d.idmap[vid];p=root.parent/'docs/data'/('s'+str(d.g[i])+'.js')
 if not p.exists():raise HTTPException(503,'该车系正在生成')
 entry=json.loads(p.read_text(encoding='utf8').split('=',1)[1][:-1])[vid]
 for a in entry['options']:a['relative_support']=relative_grade(a,bands['item'])
 for a in entry['plans'].values():a['relative_support']=relative_grade(a,bands['plan'])
 return entry
base='/api/v2'
@app.get(base+'/health')
def health():return dict(application='2.0.4',model='2.0',data='2026-12-12',vehicles=len(catalogue),fields=len(d.fs),status='ready')
@app.get(base+'/vehicles')
def vehicles(q:str='',brand:str='',series:str='',year:int=0):
 return [dict(zip(['version_id','brand','series','year','name','price_cny','group'],a)) for a in catalogue if (not brand or a[1]==brand) and (not series or a[2]==series) and (not year or a[3]==year) and q.lower() in (a[4]+a[0]).lower()]
@app.get(base+'/vehicles/{vid}')
def vehicle(vid:str):
 r=car(vid);a=catalogue[d.idmap[vid]]
 return dict(model='2.0',data='2026-12-12',name=a[4],price_cny=a[5],config={f['id']:dict(name=f['name'],code=q,value=f['values'][q] if q>=0 else None) for q,f in zip(r['values'],d.fs)},**{k:v for k,v in r.items() if k not in ('options','plans')})
@app.get(base+'/recommendations/{vid}')
def recommendations(vid:str):
 r=car(vid)
 return dict(version_id=vid,model='2.0',data='2026-12-12',status=r['status'],base=r['base'],options=[dict(**a,attribute=d.fs[d.J[a['field']]]['name'],before=d.fs[d.J[a['field']]]['values'][a['old']],target=d.fs[d.J[a['field']]]['values'][a['value']]) for a in r['options']])
@app.get(base+'/plans/{vid}')
def plans(vid:str):
 r=car(vid);return dict(version_id=vid,model='2.0',data='2026-12-12',status=r['status'],plans=r['plans'])
class Request(BaseModel):
 model_config=ConfigDict(extra='forbid',strict=True)
 version_id:str
 changes:dict[str,int]=Field(default_factory=dict)
 frozen:list[str]=Field(default_factory=list)
 limit:int=Field(10,ge=1,le=212)
 cap:float=Field(.2,gt=0,le=10)
 auto:bool=False
@app.post(base+'/evaluate')
def evaluate(r:Request):
 if r.version_id not in d.idmap:raise HTTPException(404,'车型版本不存在')
 try:
  result=configure(Session(d,m,d.idmap[r.version_id]),r.changes,r.frozen,r.limit,r.cap,r.auto)
  return dict(model='2.0',data='2026-12-12',relative_support=relative_grade(result,bands['plan']),**result)
 except ValueError as exc:raise HTTPException(422,str(exc))
app.mount('/',StaticFiles(directory=root.parent/'docs',html=True),name='demo')
