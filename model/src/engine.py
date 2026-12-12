"""Local evidence and feasible swaps. All scores on [0,1]."""
from forest import jit,route
from data import *
def init(d):
 d.J={f['id']:i for i,f in enumerate(d.fs)}
 d.A=np.zeros((len(d.fs),6,6),np.bool_)
 for j,f in enumerate(d.fs):
  for v,vals in enumerate(f['allowed']):d.A[j,v,vals]=True
 # 0-based minimum level, with explicit hardware requirements stored separately
 req={'C53':('C52',1),'X011':('X008',2),'X024':('X028',1),'X034':('X038',1),'X061':('X072',1),'X062':('C56',1),'X087':('C62',1),'X089':('X087',1),'X093':('C65',1),'X094':('C65',1),'X097':('C63',1),'X065':('X072',1),'C44':('C43',1),'X010':('C22',1),'X085':('X053',1),'X017':('X053',1)}
 d.req={d.J[k]:(d.J[b],v) for k,(b,v) in req.items()}
 w=pd.read_parquet(std/'all_levels.parquet')
 d.block=np.zeros((len(d.X),len(d.fs),6),np.int8)
 for k,t,hw,allowed in [('C65',1,'超声波雷达数',['11个及以上']),('C66',2,'车外摄像头数',['3–7个','8个及以上']),('X099',1,'车外摄像头数',['8个及以上'])]:
  d.block[:,d.J[k],t]=np.where(w[hw].isin(allowed),0,np.where(w[hw].isna(),2,1))
 for j,f in enumerate(d.fs):
  if any(k in f['name'] for k in ['后排','第二排','老板键']):d.block[d.z.seats.fillna(0).to_numpy()<4,j,:]=3
 for k in ['C32','X107','C19','C13']:
  j=d.J[k]
  if k=='C32':d.block[d.z.seats.fillna(0).to_numpy()<6,j,:]=4
  if k in ['C13','C19']:d.block[d.z.body_type.eq('三厢').to_numpy(),j,:]=4
 d.single=np.zeros_like(d.block,dtype=np.bool_)
 for j in range(len(d.fs)):
  x=d.X[:,j];d.single[:,j]=d.A[j,x,:]&(x[:,None]>=0)&(d.block[:,j]==0)
  if j in d.req:
   a,b=d.req[j];d.single[:,j]&=(d.X[:,a]>=b)[:,None]
 d.siblings=[{d.J[k] for k in fam} for fam in [('C04','V09')]]
 d.lower={d.J[k] for k in ['C25','C19','X054','X084','X077','C36','X101','X048']}
 d.vid=np.array([f['visual'] for f in d.fs])
 return d
def reasons(d,i,j,v):
 x=d.X[i,j];f=d.fs[j]
 if f['grade']=='D':return '核心工程冻结'
 if x<0:return '原值缺失'
 if not d.A[j,x,v]:return '降级、非具体目标或不可比'
 why=['','缺少配套硬件','配套硬件未知','座位数不支持或未知','车身或座椅布局限制'][d.block[i,j,v]]
 if why:return why
 if j in d.req:
  h,b=d.req[j]
  if d.X[i,h]<b:return '需先具备'+d.fs[h]['name']+' · '+d.fs[h]['values'][b]
 return ''
def check(d,i,changes):
 errors=[]
 for j,v in changes.items():
  if j in d.req:
   k,b=d.req[j]
   if changes.get(k,d.X[i,k])>=b and not d.block[i,j,v] and d.X[i,j]>=0 and d.A[j,d.X[i,j],v]:continue
  a=reasons(d,i,j,v)
  if a: errors.append(d.fs[j]['name']+' · '+a)
 if any(len(set(changes)&s)>1 for s in d.siblings):errors.append('双色车身和异色车顶不可重复计入')
 return errors
@jit
def peers(i,p,g,meta,ids,tol):
 w=np.zeros(len(p));tot=np.zeros(len(p));peak=np.zeros(len(p));n=0;k=0
 for r in ids:
  if g[i]==g[r] or p[r]<p[i]*(1-tol) or p[r]>p[i]*(1+tol):continue
  penalty=abs(p[r]-p[i])/(tol*p[i])
  for f,scale in enumerate((1.,1.,60.,600.,400.)):
   if np.isfinite(meta[r,f]) and np.isfinite(meta[i,f]):
    diff=min(1.,abs(meta[r,f]-meta[i,f])/scale)
    penalty+=diff*(.45 if f==0 else .22)
  a=np.exp(-penalty);w[r]=a;n+=1
  if tot[g[r]]==0:k+=1
  tot[g[r]]+=a;peak[g[r]]=max(peak[g[r]],a)
 for r in ids:
  if w[r]>0:w[r]*=peak[g[r]]/tot[g[r]]
 return w,n,k
@jit
def local(i,p,g,meta,ids,tol,y,ptr,idx,wt,nd,shrink):
 w,n,k=peers(i,p,g,meta,ids,tol)
 count=np.zeros(len(nd));hi=np.zeros(len(nd));sq=np.zeros(len(nd));ng=np.zeros(len(nd),np.int32)
 order=np.argsort(g[ids]);last=np.full(len(nd),-1);agg=np.zeros(len(nd));prior=0.;total=0.
 for pos in order:
  a=ids[pos]
  if w[a]<=0:continue
  prior+=w[a]*y[a];total+=w[a]
  for m in range(ptr[a],ptr[a+1]):
   h=idx[m];v=w[a]*wt[m]
   if last[h]!=g[a]:last[h]=g[a];agg[h]=0;ng[h]+=1
   sq[h]+=v*(2*agg[h]+v);agg[h]+=v;count[h]+=v;hi[h]+=v*y[a]
 if total>0:prior/=total
 ess=count**2/(sq+1e-25)
 score=(ess*hi/(count+1e-25)+shrink*prior)/(ess+shrink)
 return w,n,k,prior,score,ess,ng
@jit
def walk(row,t,nd,pr,sc,ess):
 while nd[t,0]>=0:
  val=row[nd[t,0]]
  if val<0:
   leaves=np.empty(4096,np.int32);mass=np.empty(4096)
   n=route(nd,pr,row,t,leaves,mass);value=0.;e=1e20
   for q in range(n):
    value+=sc[leaves[q]]*mass[q];e=min(e,ess[leaves[q]])
   return value,e
  t=nd[t,3] if val==nd[t,1] else nd[t,2]
 return sc[t],ess[t]
@jit
def score_one(row,nd,pr,st,sc,ess):
 ss=0.
 for root in st:ss+=walk(row,root,nd,pr,sc,ess)[0]
 return ss/len(st)
@jit
def single(row,allowed,nd,pr,st,sc,ess):
 # Only variables on the original route can alter a tree.
 d=len(row);res=np.zeros((d,6));ok=np.zeros((d,6),np.int32);before=0.
 seen=np.zeros(d,np.int32);stack=np.empty(32,np.int32)
 for l,root in enumerate(st):
  base,e=walk(row,root,nd,pr,sc,ess);before+=base;stack[0]=root;sp=1
  while sp:
   sp-=1;t=stack[sp]
   while nd[t,0]>=0:
    j=nd[t,0];x=row[j]
    if x<0:
     stack[sp]=nd[t,2];sp+=1;t=nd[t,3];continue
    if seen[j]!=l+1:
     seen[j]=l+1
     for v in range(6):
      if allowed[j,v]:
       row[j]=v;s,f=walk(row,root,nd,pr,sc,ess);row[j]=x
       if abs(s-base)>1e-12 and min(f,e)>0:
        res[j,v]+=s-base;ok[j,v]+=1
    t=nd[t,3] if x==nd[t,1] else nd[t,2]
 return before/len(st),res/len(st),ok
@jit
def batch(ids,p,g,meta,ref,tol,y,ptr,idx,wt,nd,shrink,X,pr,st,A,ok):
 pred=np.full(len(ids),np.nan);top=np.full((len(ids),10,2),-1,np.int32)
 for k,i in enumerate(ids):
  w,a,b,prior,sc,ess,ng=local(i,p,g,meta,ref,tol,y,ptr,idx,wt,nd,shrink)
  if a<30 or b<5:continue
  s,dl,ct=single(X[i].copy(),A[i]&ok,nd,pr,st,sc,ess)
  pred[k]=s
  for h in range(10):
   at=np.argmax(dl);j=at//6;v=at%6
   if dl[j,v]<=1e-10:break
   top[k,h,0]=j;top[k,h,1]=v;dl[j,:]=0.
 return pred,top
def args(d,m,tol=.2):
 return (d.p,d.g,d.meta,m['ids'],tol,m['labels'],m['ptr'],m['idx'],m['w'],m['nd'],float(m['shrink']))
def predict(d,m,ids,tol=.2):
 return batch(ids,*args(d,m,tol),m['X'],m['pr'],m['st'],d.single,m['ok'])
if __name__=='__main__':
 import forest,time
 d=init(load());c=forest.cohort(d,np.flatnonzero(d.strict));m=forest.fit(d,c,forest.cfg())
 for _ in range(2):
  now=time.time();r=predict(d,m,c['ids'][:700]);print(time.time()-now,np.nanmean(r[0]),flush=True)
