import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
from data import *
import engine as E,forest as F
from forest import jit,route
from training import get
from scipy.sparse import csr_matrix
import time,concurrent.futures as cf
@jit
def score_many(rows,base,nd,pr,st,sc,ess):
 res=np.zeros(len(rows))
 for t in st:
  b,e=E.walk(base,t,nd,pr,sc,ess)
  if e<=0:continue
  for j in range(len(rows)):
   a,p=E.walk(rows[j],t,nd,pr,sc,ess)
   if p>0:res[j]+=a-b
 return res/len(st)
@jit
def distributions(rows,nd,pr,st):
 # Flatten sparse fractional terminal distributions
 ind=[0];ix=[-1];mass=[0.]
 h=np.empty(len(nd),np.int32);u=np.empty(len(nd))
 for x in rows:
  for root0 in st:
   k=route(nd,pr,x,root0,h,u)
   for j in range(k):ix.append(h[j]);mass.append(u[j])
   ind.append(len(ix)-1)
 return np.array(ind),np.array(ix[1:]),np.array(mass[1:])
@jit
def bootstrap_scores(idx,ptr,w,y,group,weights,ids,leafmap,draw,alpha,prior):
 l=int(leafmap.max()+1);b=len(draw);g=draw.shape[1]
 mass=np.zeros((g,l));pos=np.zeros((g,l));total=np.zeros(g);high=np.zeros(g)
 for i in ids:
  a=group[i];v=weights[i]
  total[a]+=v;high[a]+=v*y[i]
  for k in range(ptr[i],ptr[i+1]):
   t=leafmap[idx[k]]
   if t>=0:mass[a,t]+=v*w[k];pos[a,t]+=v*w[k]*y[i]
 out=np.zeros((l,b));sup=np.zeros((l,b),np.bool_);r0=draw@total;pr0=draw@high
 for j in range(l):
  for h in range(b):
   neg=0.;s=0.
   for a in range(g):
    if mass[a,j]>0:
     s+=draw[h,a]*pos[a,j];neg+=draw[h,a]*mass[a,j]
   pr=pr0[h]/r0[h] if r0[h]>0 else prior
   if neg>0:out[j,h]=alpha[j]*s/neg+(1-alpha[j])*pr;sup[j,h]=True
   else:out[j,h]=pr
 return out,sup
@jit
def paired(ind,ix,mass,T,leafmap,sc,ess,boot,sup):
 n=(len(ind)-1)//T-1;b=boot.shape[1]
 draws=np.zeros((n,b));strength=np.zeros((n,T));changed=np.zeros(n,np.int32);num=np.zeros(n,np.int32)
 for a in range(n):
  for t in range(T):
   u=(a+1)*T+t
   if ind[t+1]-ind[t]==ind[u+1]-ind[u] and ix[ind[t]]==ix[ind[u]] and ind[t+1]-ind[t]==1:continue
   v=0.;e=1.e9
   for side in range(2):
    r=t if side==0 else u
    for k in range(ind[r],ind[r+1]):
     h=ix[k];v+=sc[h]*mass[k]*(-1 if side==0 else 1);e=min(e,ess[h])
   if abs(v)<1e-12:continue
   changed[a]+=1
   if e<=0:continue
   strength[a,num[a]]=e;num[a]+=1
   for h in range(b):
    total=0.;good=True
    for side in range(2):
     r=t if side==0 else u
     for k in range(ind[r],ind[r+1]):
      j=leafmap[ix[k]];good=good and sup[j,h]
      total+=boot[j,h]*mass[k]*(-1 if side==0 else 1)
    if good:draws[a,h]+=total/T
 return draws,strength,changed,num
def prepare(d,m):
 E.init(d);d.aspects=read(rules/'aspects.json')
 d.conf=read(models/'selection.json')['params']
 d.path=[]
 nd=m['nd']
 for t,top in enumerate(m['st']):
  stack=[(int(top),[])]
  while stack:
   h,seq=stack.pop();j,v,l,r,_,_=map(int,nd[h])
   if j<0:d.path.append((t,h,seq))
   else:stack.extend([(l,seq+[(j,v,False)]),(r,seq+[(j,v,True)])])
 return d
def balanced_choice(candidates):
 # Scores are absolute increments over one common baseline, not priority points.
 threshold=.9*max(g for _,g in candidates)
 return min(((ch,g) for ch,g in candidates if g>=threshold),key=lambda pair:(len(pair[0]),-pair[1]))

class Session:
 def __init__(self,d,m,i):
  self.d=d;self.m=m;self.i=i;self.x=m['X'][i].copy()
  self.nd,self.pr,self.st=m['nd'],m['pr'],m['st']
  self.weights,self.n,self.g,self.prior,self.sc,self.ess,self.ng=E.local(i,*E.args(d,m))
  self.ids=np.flatnonzero(self.weights>0)
  self.ready=self.n>=30 and self.g>=5 and (self.x>=0).sum()>=30
  self.local_ok=np.zeros_like(m['ok'])
  if len(self.ids):
   sample=d.X[self.ids]
   for v in range(5):self.local_ok[:,v]=(sample==v).any(axis=0)
  self.allow=d.single[i]&m['ok']&self.local_ok
  j=d.J['X009']
  if self.x[j] in (0,3,4):
   self.allow[j,:]=False;self.allow[j,2]=self.local_ok[j,2] and m['ok'][j,2]
  self.base,self.diff,self.ct=E.single(self.x.copy(),self.allow,self.nd,self.pr,self.st,self.sc,self.ess)
  self.pos=sorted([(int(j),int(v)) for j,v in np.argwhere(self.diff>1.e-10)],key=lambda c:(-self.diff[c],c))
  self.extra={}
  self.cache={}
  self.candidates={}
 def changes(self,changes,frozen=()):
  d=self.d;ans=dict(changes)
  for j,v in list(ans.items()):
   if j in frozen:raise ValueError('包含冻结项 '+d.fs[j]['name'])
   if not 0<=v<len(d.fs[j]['values']) or not self.m['ok'][j,v]:raise ValueError('目标档位无训练支持')
   if not self.local_ok[j,v]:raise ValueError('同价位其他车系没有该目标档位')
   if j==d.J['X009'] and not self.allow[j,v]:raise ValueError('座椅面料替换可能降级')
  reasons=E.check(d,self.i,ans)
  if reasons:raise ValueError('；'.join(reasons))
  return tuple(sorted(ans.items()))
 def rows(self,plans):
  X=np.tile(self.x,(len(plans),1))
  for i,ch in enumerate(plans):
   for j,v in ch:X[i,j]=v
  return X
 def scores(self,plans):
  if not plans:return np.array([])
  return score_many(self.rows(plans),self.x,self.nd,self.pr,self.st,self.sc,self.ess)
 def quantify(self,plans):
  if not plans:return []
  ind,ix,w=distributions(self.rows([()]+plans),self.nd,self.pr,self.st)
  touched,rev=np.unique(ix,return_inverse=True)
  mapping=np.full(len(self.nd),-1);mapping[touched]=np.arange(len(touched))
  groups=np.full(len(self.d.g),-1);groups[self.ids]=np.unique(self.d.g[self.ids],return_inverse=True)[1]
  rng=np.random.default_rng(20261212+self.i)
  draw=rng.multinomial(self.g,np.full(self.g,1/self.g),200).astype(float)
  e=self.ess[touched];a=e/(e+float(self.m['shrink']))
  boot,sup=bootstrap_scores(self.m['idx'],self.m['ptr'],self.m['w'],self.m['labels'],groups,self.weights,self.ids,mapping,draw,a,self.prior)
  samples,ef,ct,num=paired(ind,ix,w,len(self.st),mapping,self.sc,self.ess,boot,sup)
  stats=[]
  for k,ch in enumerate(plans):
   rate=float(np.mean(samples[k]>1e-10));low=float(np.quantile(samples[k],.1));eff=float(np.median(ef[k,:num[k]])) if num[k] else 0.
   rank=2 if rate>=.90 and low>0 and num[k]>=5 and eff>=5 else 1 if rate>=.70 and num[k]>=3 and eff>=3 else 0
   imp=any(self.d.im[self.i,j] for j,v in ch)
   if imp:rank=max(0,rank-1)
   stats.append(dict(strength=['弱','中','强'][rank],rate=round(rate,4),q10=round(low,8),trees=int(num[k]),changed=int(ct[k]),ess=round(eff,2),imputed=imp))
  return stats
 def pack(self,ch,delta,ev):
  return dict(changes={self.d.fs[j]['id']:int(v) for j,v in ch},delta=round(float(delta),10),relative=round(float(delta/self.base),9) if self.base>=.01 else None,after=round(float(self.base+delta),10),**ev)
 def custom(self,ch):
  if not self.ready:raise ValueError('有效参考不足')
  check=self.changes(ch);gain=self.scores([check])[0]
  return self.pack(check,gain,self.quantify([check])[0])
 def packages(self,frozen):
  arr=[]
  for j,(p,t) in self.d.req.items():
   if j in frozen or p in frozen or self.x[p]>=t or self.x[p]<0 or self.x[j]<0:continue
   for v in np.flatnonzero(self.d.A[j,self.x[j]]):
    try:arr.append(self.changes([(j,int(v)),(p,t)]))
    except ValueError:pass
  return arr
 def paths(self,frozen):
  # resolve each supported higher leaf with the fewest legal changes
  d=self.d;cost={};base={};x=self.x
  for t,h,seq in d.path:
   if self.ess[h]<=0:continue
   if t not in base:base[t]=E.walk(x,self.st[t],self.nd,self.pr,self.sc,self.ess)[0]
   if self.sc[h]<=base[t]:continue
   req={}
   for j,v,yes in seq:
    if x[j]<0:break
    if (x[j]==v)!=yes:
     if j in frozen:break
     req[j]=0
   else:
    if not req or len(req)>10:continue
    for j in req:
     vv=[int(v) for v in np.flatnonzero(self.allow[j]) if all((v==q)==a for k,q,a in seq if k==j)]
     if not vv:break
     req[j]=max(vv,key=lambda v:self.diff[j,v])
    else:
     if E.check(d,self.i,req):continue
     key=tuple(sorted(req.items()))
     if key not in cost:cost[key]=(t,h,seq)
  self.path_info=cost
  return list(cost)
 def combine(self,frozen=(),limit=10,cap=.2):
  allp={};over={};path=self.paths(frozen);pathscores=self.scores(path)
  bestpath=None
  for ch,g in zip(path,pathscores):
   if g<=1e-10:continue
   if bestpath is None or (len(ch),-g)<(len(bestpath[0]),-bestpath[1]):bestpath=(ch,g)
  pool=[(j,v) for j,v in self.pos if j not in frozen]
  extras=self.packages(frozen);initial=extras+path
  # A component can be useful on a path even when its isolated gain is not positive.
  pool=sorted(set(pool).union(*(set(ch) for ch in initial)))
  previous={():0.};seen=set()
  for k in range(1,limit+1):
   cand={}
   for ch in initial:
    if len(ch)==k:cand[ch]=-1.
   for ch,base in previous.items():
    js={j for j,v in ch}
    for j,v in pool:
     if j in js:continue
     bucket=tuple(sorted(ch+((j,v),)))
     if bucket in cand and cand[bucket]<=base:continue
     if not self.allow[j,v] or any(j in s and js&s for s in self.d.siblings):
      if E.check(self.d,self.i,dict(bucket)):continue
     cand[bucket]=base
   choices=list(cand)
   if not choices:
    previous={};continue
   dl=self.scores(choices)
   ranked={}
   for ch,score in zip(choices,dl):
    if score<=max(0.,cand[ch])+1e-10:continue
    if score>cap*self.base+1e-10:
     if k not in over or over[k][1]<score:over[k]=(ch,score)
    else:ranked[ch]=score
   previous=dict(sorted(ranked.items(),key=lambda q:-q[1])[:30])
   if previous:allp.update(previous)
  answer={}
  # The first six cumulative winners are pruned individually before selection.
  for k in sorted(set(range(1,min(6,limit)+1))|{limit}):
   sub=[(ch,g) for ch,g in allp.items() if len(ch)<=k]
   if sub:answer[str(k)]=max(sub,key=lambda entry:(entry[1],-len(entry[0])))
  if over:answer['over']=max(over.values(),key=lambda entry:entry[1])
  if bestpath:answer['path']=bestpath
  for name,(ch,g) in list(answer.items()):
   if name=='path':continue
   while len(ch)>1:
    subsets=[ch[:k]+ch[k+1:] for k in range(len(ch))]
    subsets=[a for a in subsets if not E.check(self.d,self.i,dict(a))]
    if not subsets:break
    deltas=self.scores(subsets)
    sel=[k for k,dd in enumerate(deltas) if dd>=g-1e-10 and (name=='over' or dd<=self.base*cap+1e-10)]
    if not sel:break
    at=max(sel,key=lambda k:deltas[k]);ch=subsets[at];g=deltas[at]
   answer[name]=(ch,g)
  if limit>=6 and '6' in answer:
   answer['6']=balanced_choice([answer[str(k)] for k in range(1,7) if str(k) in answer])
  return {k:v for k,v in answer.items() if k in {'3','6','10','over','path',str(limit)}}
 def result(self):
  d=self.d;i=self.i
  response=dict(id=d.z.index[i],peers=self.n,series=self.g,reference=bool(self.m['labels'][i]<0 or not d.strict[i]),base=round(self.base,10) if self.ready else None,options=[],plans={})
  if not self.ready:
   response['status']='参考不足' if self.n<30 or self.g<5 else '配置不足';return response
  combos=self.combine();singles=[((j,v),) for j,v in self.pos];plans=singles+[v[0] for v in combos.values()]
  ev=self.quantify(plans)
  for k,ch in enumerate(singles):
   j,v=ch[0];f=d.fs[j];old=self.x[j];s=self.diff[j,v]
   assert not E.check(d,i,dict(ch)) and ev[k]['trees']>0
   same=d.X[self.ids,j]==v
   item=dict(field=f['id'],old=int(old),value=int(v),target_n=int(same.sum()),target_series=len(np.unique(d.g[self.ids[same]])),**self.pack(ch,s,ev[k]))
   if not item['target_n']:continue
   response['options'].append(item)
  response['status']=('仅供参考' if response['reference'] else '正常推荐') if response['options'] else '无正增益'
  for k,(name,(ch,dl)) in enumerate(combos.items(),len(singles)):
   self.changes(ch)
   if ev[k]['trees']<1:continue
   rec=self.pack(ch,dl,ev[k])
   if name=='path':
    t,h,seq=self.path_info[ch]
    rec.update(tree=t,leaf=h,tests=[[d.fs[j]['id'],v,bool(yes)] for j,v,yes in seq])
   response['plans'][name]=rec
  return response
def load_all():
 m=get();d=prepare(load(),m)
 return d,m
def key_hash():
 return hashlib.sha256(''.join(sha(p) for p in [models/'release.npz',models/'selection.json',rules/'features.json',train/'fingerprints.json',train/'levels.parquet',train/'imputed.parquet',std/'versions.parquet',std/'all_levels.parquet',*[root/'src'/x for x in ('engine.py','recommend.py','forest.py','data.py','training.py')]]).encode()).hexdigest()[:12]
def run(limit=None,workers=5):
 d,m=load_all();folder=out/'cache';folder.mkdir(exist_ok=True)
 sig=key_hash()
 folder=folder/sig;folder.mkdir(exist_ok=True)
 def job(i):
  path=folder/f'{i:04d}.json'
  if not path.exists():
   s=Session(d,m,i);r=s.result()
   tmp=path.with_suffix('.part');tmp.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(path)
  return i
 start=time.time();job(0)
 print('warm',time.time()-start,sig,flush=True)
 if workers>1 and not limit:
  from parallel import shard
  with cf.ProcessPoolExecutor(workers) as pool:
   list(pool.map(shard,[(5583-j,-1,workers,sig) for j in range(workers)]))
 with cf.ThreadPoolExecutor(workers) as pool:
  for j in pool.map(job,range(limit or len(d.X))):
   if j%100==99:print(j+1,round(time.time()-start,2),flush=True)
 if not limit:
  write(out/'ready.json',dict(folder=sig,rows=len(d.X),seconds=time.time()-start))
if __name__=='__main__':run(workers=8)
