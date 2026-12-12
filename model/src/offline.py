"""Generate the offline forest and per-series paired resamples, for file:// and http://."""
import json,base64
import numpy as np
from data import root,read
def export_outcomes(d,m):
 # Only the independent reference pool, indexed like the offline model.
 ordered=['mean_G%02d'%k for k in range(1,22)]
 rows=d.z[['q_bar',*ordered]].to_numpy(dtype=float)
 ids=m['ids']
 assert np.all(np.isfinite(rows[ids,0])) and np.nanmax(abs(rows[ids,1:]))<=1
 assert np.allclose(rows[:,1:],d.S,equal_nan=True)
 payload={int(i):[round(float(x),9) if np.isfinite(x) else None for x in rows[i]] for i in ids}
 (root.parent/'docs/local/outcomes.js').write_text('window.NEVOutcomes='+json.dumps(payload,separators=(',',':'),allow_nan=False)+';',encoding='utf8')

def export_choices(d,m):
 # One 6-bit mask per version and feature. Prerequisites may become satisfied inside a bundle.
 from engine import peers
 masks={}
 for i,vid in enumerate(d.z.index):
  w,n,groups=peers(i,d.p,d.g,d.meta,m['ids'],.2)
  if n<30 or groups<5:continue
  seen=np.zeros_like(m['ok'],dtype=bool)
  sample=d.X[w>0]
  for v in range(6):seen[:,v]=(sample==v).any(axis=0)
  x=d.X[i]; rows=d.A[np.arange(len(x)),x] & (x[:,None]>=0) & (d.block[i]==0) & m['ok'] & seen
  j=d.J['X009']
  if x[j] in (0,3,4):rows[j,[0,1,3,4,5]]=False
  masks[vid]=''.join(chr(64+int(k)) for k in (rows @ (1<<np.arange(6))))
 (root.parent/'docs/local/choices.js').write_text('window.NEVChoices='+json.dumps(masks,separators=(',',':'))+';',encoding='utf8')
 print('choice masks:',len(masks))
def export(d,m):
 loc=root.parent/'docs/local'
 loc.mkdir(exist_ok=True)
 export_outcomes(d,m)
 export_choices(d,m)
 def emit(name,obj):
  (loc/(name+'.js')).write_text('window.'+('NEVForest' if name=='model' else 'NEVDraws')+'='+json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+';',encoding='utf8')
 spec={k:m[k].tolist() for k in ('nd','pr','st','shrink','ids','ptr','idx','w','labels')}
 spec.update(meta=[[float(x) if np.isfinite(x) else None for x in row] for row in d.meta],
             req={d.fs[j]['id']:[d.fs[h]['id'],t] for j,(h,t) in d.req.items()},
             excl=[[d.fs[h]['id'] for h in sorted(s)] for s in d.siblings])
 emit('model',spec)
 pool=m['ids']
 for group in np.unique(d.g):
  records={}
  for i in np.flatnonzero(d.g==group):
   others=pool[(d.g[pool]!=group)&(d.p[pool]>=.8*d.p[i])&(d.p[pool]<=1.2*d.p[i])]
   g=len(np.unique(d.g[others]))
   if len(others)<30 or g<5:continue
   draws=np.random.default_rng(20261212+int(i)).multinomial(g,np.full(g,1/g),200).astype('uint8').ravel()
   assert draws.max()<16
   records[d.z.index[i]]=base64.b64encode((draws[::2]*16+draws[1::2]).tobytes()).decode('ascii')
  emit('b'+str(group),records)
if __name__=='__main__':
 from product import load_all
 export(*load_all())
