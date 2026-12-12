"""NEV Improve 2.0 command line. Python 3.12."""
import os,sys,argparse,subprocess,webbrowser,threading
from pathlib import Path
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
os.chdir(ROOT)
def main():
 p=argparse.ArgumentParser(description='NEV Improve 2.0')
 p.add_argument('action',choices=['prepare','validate-data','train','evaluate','recommend','recommend-all','export-web','serve','verify','report'])
 p.add_argument('--id',default='supplier:690575');p.add_argument('--workers',default=6,type=int)
 p.add_argument('--update-release',action='store_true',help='在本地用新参数刷新发布权重');p.add_argument('--tune',action='store_true');p.add_argument('--port',default=17861,type=int);p.add_argument('--open',action='store_true')
 opt=p.parse_args();cmd=opt.action
 import data
 if cmd=='prepare':data.prepare()
 elif cmd=='validate-data':
  import numpy as np,forest
  d=data.load();c=forest.cohort(d,np.flatnonzero(d.strict))
  for k,h in data.read(data.train/'fingerprints.json').items():assert data.sha(data.snap/k)==h,k
  assert len(c['ids'])==4497 and len(d.fs)==212
  print('OK',len(d.X),len(c['ids']))
 elif cmd=='train':
  import training as t
  if opt.tune:t.main()
  else:
   import forest as F,engine as E,numpy as np
   d=E.init(data.load());t.split(d);params=data.read(data.models/'selection.json')['params']
   a=F.fit(d,F.cohort(d,np.flatnonzero(d.strict)),params)
   old=t.get() if (data.models/'release.npz').exists() else None
   t.save(a,'retrained')
   if opt.update_release:
    t.save(a,'release')
    print('已更新本地权重，请重新生成所有推荐和网页数据')
   elif old:
    assert all(np.array_equal(old[k],a[k],equal_nan=True) for k in old),'发布模型与重训练模型存在差异。新模型保存在 retrained.npz，未覆盖发布模型'
   else:t.save(a,'release')
   print('OK · retrained.npz',len(a['ids']),len(a['nd']))
 elif cmd=='evaluate':
  import validation
  validation.main()
 elif cmd=='recommend':
  import product as v,json
  d,m=v.load_all()
  if opt.id not in d.idmap:raise SystemExit('未知车型编号')
  i=d.idmap[opt.id];r=v.fmt(d,i,v.Session(d,m,i).result())
  for o in r['options']:
   f=d.fs[d.J[o['field']]];o.update(name=f['name'],before=f['values'][o['old']],target=f['values'][o['value']])
  print(json.dumps(r,ensure_ascii=False,indent=2))
 elif cmd=='recommend-all':
  import recommend,report
  recommend.run(workers=max(1,min(opt.workers,10)));report.build()
 elif cmd=='report':
  import report
  report.build()
 elif cmd=='export-web':
  import product
  product.export()
 elif cmd=='serve':
  import uvicorn
  from api.server import app
  if opt.open:threading.Timer(1.5,lambda:webbrowser.open('http://127.0.0.1:'+str(opt.port)+'/')).start()
  uvicorn.run(app,host='127.0.0.1',port=opt.port)
 elif cmd=='verify':
  subprocess.run([sys.executable,'run.py','validate-data'],check=True)
  subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],check=True)
if __name__=='__main__':main()
