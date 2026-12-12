"""Reproducible development, temporal backtest and one held-out series evaluation."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import time,copy,optuna,concurrent.futures as cf
from sklearn import metrics as mt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from data import *
import engine as E,forest as F
SEED=20261212
def metrics(y,p):
 mask=np.isfinite(p)&(y>=0);y=y[mask];p=p[mask];q=p>=.5
 return dict(N=len(y),accuracy=mt.accuracy_score(y,q),precision=mt.precision_score(y,q,zero_division=0),recall=mt.recall_score(y,q,zero_division=0),F1=mt.f1_score(y,q,zero_division=0),balanced=mt.balanced_accuracy_score(y,q),AUC=mt.roc_auc_score(y,p),AP=mt.average_precision_score(y,p),Brier=mt.brier_score_loss(y,p))
def hist(d,ids,top,pairs=None,details=False):
 pair=d.pairs if pairs is None else pairs
 pos=np.full(len(d.X),-1);pos[ids]=np.arange(len(ids))
 a,b=pair.T;valid=(pos[a]>=0)&d.strict[b]&(pos[b]>=0)&(d.meta[b,2]>d.meta[a,2])
 a,b=a[valid],b[valid];t=top[pos[a]];J=t[:,:,0];V=t[:,:,1]
 x=d.X[a[:,None],J];y=d.X[b[:,None],J]
 known=(J>=0)&(x>=0)&(y>=0);chg=known&(x!=y)
 exact=chg&(y==V)
 direction=chg&d.A[J,x,y]&(~d.vid[J]|exact)
 ret=dict(pairs=len(a),coverage=(J[:,0]>=0).mean(),hit5=chg[:,:5].any(1).mean(),hit10=chg.any(1).mean(),dir5=direction[:,:5].any(1).mean(),dir10=direction.any(1).mean(),exact10=exact.any(1).mean(),known=int(known.sum()),dir_precision=direction.sum()/max(1,known.sum()),value_precision=exact.sum()/max(1,known.sum()))
 if details:
  r=pd.DataFrame(dict(prev=d.z.index[a],new=d.z.index[b],has_top=J[:,0]>=0,hit5=chg[:,:5].any(1),hit10=chg.any(1),dir10=direction.any(1),exact10=exact.any(1),sales_delta=d.y[b]-d.y[a],sales_up=d.y[b]>d.y[a],price_delta=d.p[b]-d.p[a],opinion_delta=d.z.综合口碑.values[b]-d.z.综合口碑.values[a]))
  r['top10']=[' '.join(d.fs[j]['id']+'='+str(v) for j,v in row if j>=0) for row in t]
  return ret,r
 return ret
def split(d):
 groups=np.random.default_rng(SEED).permutation(np.unique(d.g))
 hold,dev=np.split(groups,[round(len(groups)*.2)])
 folds=np.array_split(dev,5)
 d.fold=np.full(len(d.g),-1)
 for k,b in enumerate(folds):d.fold[np.isin(d.g,b)]=k
def sets(d,k,mask=None,tol=.2):
 a,b=(d.fold>=0,d.fold<0) if k<0 else ((d.fold>=0)&(d.fold!=k),d.fold==k)
 ref=np.flatnonzero(a&(d.strict if mask is None else mask));c=F.cohort(d,ref,tol)
 ids=np.flatnonzero(b&d.strict&(c['labels']>=0))
 assert not np.intersect1d(d.g[ref],d.g[ids]).size
 return c,ids
def evaluate(d,m,ids,tol=.2):
 p,top=E.predict(d,m,ids,tol);ix=np.isfinite(p);ids=ids[ix]
 return {**metrics(m['labels'][ids],p[ix]),**hist(d,ids,top[ix])},ids,p[ix],top[ix]
def baselines(d,c,ids):
 tr=c['ids'];x=c['X'];y=c['labels']
 enc=OneHotEncoder(handle_unknown='ignore');a=enc.fit_transform(x[tr]);b=enc.transform(x[ids])
 ret={}
 for k,mod in [('DecisionTree',DecisionTreeClassifier(random_state=SEED,min_samples_leaf=20,max_depth=8)),('RandomForest',RandomForestClassifier(n_estimators=100,min_samples_leaf=5,random_state=SEED,n_jobs=1))]:
  ret[k]=metrics(y[ids],mod.fit(a,y[tr]).predict_proba(b)[:,1])
 p=np.array([y[tr][(d.p[tr]>=.8*d.p[i])&(d.p[tr]<=1.2*d.p[i])].mean() for i in ids])
 ret['LocalMajority']=metrics(y[ids],p)
 return ret
def weak(d,c,ids):
 rng=np.random.default_rng(SEED);tr=c['ids'];freq=np.stack([(d.X[tr]==j).mean(0) for j in range(6)],axis=1)
 res={}
 for k in ['random','popular']:
  t=np.full((len(ids),10,2),-1)
  for i,h in enumerate(ids):
   ok=d.single[h]&c['ok']
   sc=np.where(ok,rng.random(ok.shape) if k=='random' else freq,-1)
   js=np.argsort(-sc.max(1))[:10];js=js[sc.max(1)[js]>=0]
   t[i,:len(js)]=np.c_[js,sc[js].argmax(1)]
  res[k]=hist(d,ids,t)
 return res
def model3(q):
 return {**F.cfg(3),'weights':[q/4]*4+[(1-q)/3]*3}
def history_key(row):return float(row['dir10']+.05*row['exact10']+.03*row['balanced']+.01*row['coverage'])
def tune(d):
 optuna.logging.set_verbosity(optuna.logging.WARNING)
 sets5=[sets(d,k) for k in range(5)]
 cache=out/'cv';cache.mkdir(exist_ok=True)
 log={}
 def run(key,config,seed=SEED):
  file=cache/(key+'.json')
  if file.exists():
   q=read(file)
   if q['cfg']==config and q['seed']==seed and q.get('signature')==sig:log[key]=q;return q['score']
  def part(t):
   c,ids=t;m=F.fit(d,c,config,seed)
   a,ii,_,top=evaluate(d,m,ids)
   return a
  rows=list(pool.map(part,sets5))
  mean=pd.DataFrame(rows).mean().to_dict()
  record=dict(cfg=config,seed=seed,score=history_key(mean),folds=rows,mean=mean,signature=sig)
  log[key]=record;write(file,record);print(key,round(mean['dir10'],4),round(mean['balanced'],4),flush=True)
  return record['score']
 sig=''.join(sha(root/'src'/i) for i in ['forest.py','training.py','engine.py','data.py'])+sha(train/'fingerprints.json')
 with cf.ThreadPoolExecutor(5) as pool:
  for k in [1,2,4]:run('M'+str(k),F.cfg(k))
  for v in [.5,.6,.7,.8]:run('M3_'+str(v),model3(v))
  study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=SEED))
  def trial(t):
   p=F.cfg(2);p.update(weights=[t.suggest_int('w'+str(j),0,10)*10 for j in range(7)],depth=t.suggest_categorical('depth',[6,8,10,12]),features=t.suggest_categorical('features',[11,15,24,212]),leaf=t.suggest_categorical('leaf',[10,20,30,40]),shrink=t.suggest_categorical('shrink',[5,10,20]))
   return run('T%02d'%t.number,p)
  study.optimize(trial,n_trials=50)
  best=sorted(log,key=lambda k:-log[k]['score'])[:3]
  for k in best:
   for nt in [64,128]:run(k+'_'+str(nt),dict(log[k]['cfg'],trees=nt))
  cand=[(k,log[k]) for name in best for k in (name,name+'_64',name+'_128')]
  near=max(x['score'] for k,x in cand)-.005
  final={}
  for name,rec in cand:
   ps=rec['cfg'];scores=[rec['mean']['dir10']]
   for delta in [1,2]:
    key=f'{name}_seed{delta}';run(key,ps,SEED+delta);scores.append(log[key]['mean']['dir10'])
   if rec['score']>=near:
    final[name]=np.mean(scores)-np.std(scores)+.04*rec['mean']['balanced']+.01*rec['mean']['coverage']-.00005*ps['trees']
  winner=max(final,key=final.get)
  cfg=log[winner]['cfg']
  pd.DataFrame([dict(model=k,**rec['mean'],score=rec['score'],**{'sd_'+m:v for m,v in pd.DataFrame(rec['folds']).std().items()}) for k,rec in log.items()]).to_csv(out/'cross_validation.csv',index=False)
  write(models/'selection.json',dict(chosen=winner,params=cfg,shortlist=best,stable=final,seed=SEED,cv=log[winner]))
  print('Selected',winner,cfg,flush=True)
 return cfg
def save(m,name):np.savez_compressed(models/(name+'.npz'),**m)
def get(name='release'):
 with np.load(models/(name+'.npz')) as a:return dict(a)
def release(d,cfg):
 c=F.cohort(d,np.flatnonzero(d.strict))
 m=F.fit(d,c,cfg);save(m,'release')
 print('Release',len(c['ids']),len(m['nd']),flush=True)
def main():
 d=E.init(load());split(d)
 pd.DataFrame(dict(version_id=d.z.index,series_id=d.z.series_id,fold=d.fold)).to_csv(valid/'partition.csv',index=False)
 cfg=tune(d)
 c,ids=sets(d,-1)
 m=F.fit(d,c,cfg);save(m,'test')
 scores,ii,p,top=evaluate(d,m,ids)
 table={'PS':scores,**baselines(d,c,ii),**weak(d,c,ii)}
 write(out/'holdout.json',table)
 pd.DataFrame(dict(version_id=d.z.index[ii],label=c['labels'][ii],score=p)).to_csv(out/'holdout_predictions.csv',index=False)
 hist(d,ii,top,details=True)[1].to_csv(out/'history_test.csv',index=False,encoding='utf-8-sig')
 release(d,cfg)
 print('Test',table,flush=True)
if __name__=='__main__':main()
