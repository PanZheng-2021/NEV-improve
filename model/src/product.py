"""Application scoring scale. Display only: does not change the forest or sort order."""
from data import *
from recommend import Session,load_all
def priority(d,rec):
 gain=rec['delta'];costs={'A':1.,'B':.65,'C':.35}
 ease=np.mean([costs[d.fs[d.J[k]]['grade']] for k in rec['changes']]) if rec['changes'] else 0
 value=100*max(0,gain)/(max(0,gain)+.01)*(.40+.20*rec['rate']+.15*min(1.,rec['trees']/5)+.15*min(1.,rec['ess']/5)+.10*ease)*(.85 if rec['imputed'] else 1.)
 return round(float(value),1)
def enrich(d,r):
 for rec in list(r['plans'].values())+r['options']:rec['priority']=priority(d,rec)
 return r
def configure(sess,changes,frozen=(),limit=10,cap=.2,auto=False):
 d=sess.d
 if not sess.ready:raise ValueError('可比样本不足，无法评分')
 if not set([*changes,*frozen])<=set(d.J):raise ValueError('属性编号无效')
 if set(changes)&set(frozen):raise ValueError('已冻结项不能更改')
 if len(changes)>limit:raise ValueError('当前方案超过最大修改数')
 if not 1<=limit<=212 or not 0<cap<=10:raise ValueError('方案参数超出范围')
 if auto:
  if limit>10:raise ValueError('自动方案最多搜索10项')
  plans=sess.combine(set(d.J[k] for k in frozen),limit,cap)
  if str(limit) not in plans:raise ValueError('给定上限内未找到可用组合，请调整冻结项或上限')
  changes={d.fs[j]['id']:v for j,v in plans[str(limit)][0]}
 if not changes:raise ValueError('请至少选择一项')
 rec=sess.custom({d.J[k]:v for k,v in changes.items()})
 if not rec['trees']:raise ValueError('没有同时支持改前、改后评分的可比样本')
 rec.update(priority=priority(d,rec),base=round(float(sess.base),10),above_cap=bool(rec['relative'] and rec['relative']>cap),version_id=d.z.index[sess.i])
 return rec
def fmt(d,i,r):
 z=d.z.iloc[i];vals=[int(v) for v in d.X[i]]
 means=[None if np.isnan(v) else round(float(v),3) for v in d.S[i]]
 return dict(**enrich(d,r),values=vals,imputed=np.flatnonzero(d.im[i]).tolist(),opinion=means,mentions=z.filter(regex='^n_G').astype(int).tolist(),reviews=int(z.评论条数),sales_source=z.销量来源,months=int(z.n_v),launch=z.launch_ym,seats=None if pd.isna(z.seats) else int(z.seats),body=z.body_type)
def catalog(d):
 return [[vid,b,n,int(y),v,int(p),int(g)] for (vid,b,n,y,v,p),g in zip(d.z[['brand','series_name','model_year','version_name','price_cny']].itertuples(),d.g)]
def webdata(d,folder,subset=None):
 loc=root.parent/'docs/data';loc.mkdir(exist_ok=True)
 cat=catalog(d);gallery=read(std/'gallery.json');palettes=read(std/'palettes.json')
 def js(k,x):
  (loc/(k+'.js')).write_text('window.'+('NEV' if k=='index' else 'CARS')+'='+json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';',encoding='utf8')
 js('index',dict(catalog=cat,features=d.fs,aspects=d.aspects,version='2.0',stamp='2026-12-12'))
 for g in np.unique(d.g):
  if subset is not None and g not in subset:continue
  records={}
  for i in np.flatnonzero(d.g==g):
   p=folder/f'{i:04d}.json'
   if not p.exists():continue
   vid=d.z.index[i];r=fmt(d,i,read(p));r['images']=gallery[vid];r['palettes']=palettes[vid];records[vid]=r
  js('s'+str(g),records)
def export():
 from offline import export as local_model
 from relative_support import calibrate
 from recommend import key_hash
 folder=out/'cache'/read(out/'ready.json')['folder']
 if folder.name!=key_hash() or len(list(folder.glob('*.json')))!=5584:
  raise RuntimeError('请先用本次模型运行 python run.py recommend-all，再导出网页。')
 calibrate()
 d,m=load_all();local_model(d,m);webdata(d,out/'cache'/read(out/'ready.json')['folder'])
if __name__=='__main__':export()
