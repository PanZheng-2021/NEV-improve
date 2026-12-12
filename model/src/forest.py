"""PS forest with series-disjoint estimation, local price peers and fractional missing routes."""
import numpy as np
from numba import njit
jit=njit(cache=True,nogil=True)
@jit
def labels(p,y,g,ref,ids,tol):
 out=np.full(len(y),-1,np.int8);cut=np.full(len(y),np.nan);ng=len(p)
 for i in ids:
  seen=np.zeros(ng,np.bool_); n=0;k=0
  vals=np.empty(len(ref))
  for r in ref:
   if g[r]!=g[i] and p[i]*(1-tol)<=p[r]<=p[i]*(1+tol):
    vals[n]=y[r];n+=1
    if not seen[g[r]]:seen[g[r]]=True;k+=1
  if n>=30 and k>=5:
   cut[i]=np.median(vals[:n]);out[i]=int(y[i]>=cut[i])
 return out,cut
@jit
def support(X,g,ids):
 n,d=X.shape
 ok=np.zeros((d,6),np.bool_)
 for j in range(d):
  cnt=np.zeros(6,np.int32);grp=np.zeros(6,np.int32);seen=np.zeros((6,n),np.bool_)
  for i in ids:
   v=X[i,j]
   if v>=0:
    cnt[v]+=1
    if not seen[v,g[i]]:grp[v]+=1;seen[v,g[i]]=True
  for k in range(6):ok[j,k]=cnt[k]>=30 and grp[k]>=5
 return ok
@jit
def split(X,S,g,Y,ap,ids,ok,weights,minleaf,maxfeat,mode):
 d=X.shape[1];raw=np.zeros((6*d,7));avail=np.zeros(6*d); feats=np.empty((d*6,3),np.int32)
 perm=np.random.permutation(d);m=0;nf=0
 # Duplicated rows of one series count once towards sentiment evidence.
 flags=np.zeros((6,len(X)),np.int32);stamp=0
 for j in perm:
  counts=np.zeros(6,np.int32);pos=np.zeros(6,np.int32)
  n=0;yy=0
  for i in ids:
   v=X[i,j]
   if v<0 or not ok[j,v]:continue
   counts[v]+=1;n+=1;pos[v]+=Y[i];yy+=Y[i]
  start=m
  for t in range(6):
   a=counts[t];b=n-a
   if a<minleaf or b<minleaf:continue
   feats[m,0]=j;feats[m,1]=t;feats[m,2]=a
   p=np.round(pos[t]/a,2);q=np.round((yy-pos[t])/b,2)
   raw[m,0]=np.rint(200*(1-(a*(p*p+(1-p)**2)+b*(q*q+(1-q)**2))/n))
   raw[m,1]=np.rint(100*((yy-pos[t])*(1-2*q)+b*q*q)/b)
   raw[m,2]=np.rint(400*a*b*(p-q)**2/(n*n))
   raw[m,3]=np.rint(100*max((yy-pos[t])/max(1,yy),(b-yy+pos[t])/max(1,n-yy)))
   m+=1
  if start==m:continue
  nf+=1
  if mode!=4:
   bins=np.zeros((6,3));eff=np.zeros(6);coverage=np.zeros(6);na=0
   for asp in ap[j]:
    if asp<0:break
    na+=1;stamp+=1
    cnt=np.zeros(6);su=np.zeros(6);sq=np.zeros(6);bc=np.zeros((6,3));ng=np.zeros(6)
    for i in ids:
     v=X[i,j];s=S[i,asp]
     if v<0 or not ok[j,v] or np.isnan(s):continue
     cnt[v]+=1;su[v]+=s;sq[v]+=s*s;bc[v,0 if s<-.33 else 1 if s<.33 else 2]+=1
     if flags[v,g[i]]!=stamp:flags[v,g[i]]=stamp;ng[v]+=1
    tot=cnt.sum();su0=su.sum();sq0=sq.sum()
    for h in range(start,m):
     t=feats[h,1];a=cnt[t];b=tot-a
     if a<5 or b<5 or ng[t]<3:continue
     if np.max(ng[:t])<3 if t>0 else True:
      enough=False
      for u in range(6):
       if u!=t and ng[u]>=3:enough=True
      if not enough:
       ss=np.empty(3,np.int32);nn=0
       for i in ids:
        v=X[i,j]
        if v>=0 and v!=t and ok[j,v] and not np.isnan(S[i,asp]):
         add=True
         for k in range(nn):
          if g[i]==ss[k]:add=False
         if add:ss[nn]=g[i];nn+=1
         if nn==3:break
       if nn<3:continue
     p=np.round(su[t]/a,2);q=np.round((su0-su[t])/b,2)
     eff[t]+=1;coverage[t]+=tot/n
     raw[h,4]+=400*a*b*(p-q)**2/(tot*tot)
     raw[h,5]+=100*max(0.,sq0-sq[t]-2*q*(su0-su[t])+q*q*b)/b
     for l in range(3):
      total=bc[:,l].sum()
      if total>0:bins[t,l]+=100*(total-bc[t,l])/total
   for h in range(start,m):
    t=feats[h,1];k=eff[t]
    if k>0:
     avail[h]=coverage[t]/na
     raw[h,4]=np.rint(raw[h,4]/k);raw[h,5]=np.rint(raw[h,5]/(k*k));raw[h,6]=np.rint(bins[t].max()/k)
  if nf>=maxfeat:break
 if m==0:return -1,-1
 scores=np.zeros(m)
 for l in range(7):
  if weights[l]==0:continue
  lo=1e10;hi=-1e10
  for h in range(m):
   if l<4 or avail[h]>0:
    lo=min(lo,raw[h,l]);hi=max(hi,raw[h,l])
  if hi<=lo:continue
  for h in range(m):
   if l>=4 and avail[h]<=0:continue
   z=(raw[h,l]-lo)/(hi-lo)
   if l==0 or l==1 or l==5:z=1-z
   scores[h]+=z*weights[l]*(1. if l<4 else avail[h])
 best=np.argmax(scores)
 return feats[best,0],feats[best,1]
@jit
def grow(X,S,g,Y,ap,ids,ok,weights,depth,minleaf,maxfeat,mode,seed):
 np.random.seed(seed)
 # Columns: feature, value, left, right, node count, depth, P(equal) in separate array.
 nodes=np.full((len(ids)*2+1,6),-1,np.int32);pr=np.zeros(len(nodes));stack=[(0,ids,0)];size=1
 while len(stack)>0:
  h,ix,dep=stack.pop()
  nodes[h,4]=len(ix);nodes[h,5]=dep
  if dep>=depth or len(ix)<minleaf*2 or Y[ix].min()==Y[ix].max():continue
  j,v=split(X,S,g,Y,ap,ix,ok,weights,minleaf,maxfeat,mode)
  if j<0:continue
  yes=np.empty(len(ix),np.int64);no=yes.copy();a=0;b=0
  for i in ix:
   t=X[i,j]
   if t<0 or not ok[j,t]:continue
   if t==v:yes[a]=i;a+=1
   else:no[b]=i;b+=1
  nodes[h,0]=j;nodes[h,1]=v;nodes[h,2]=size;nodes[h,3]=size+1;pr[h]=a/(a+b)
  stack.append((size,no[:b].copy(),dep+1));stack.append((size+1,yes[:a].copy(),dep+1));size+=2
 return nodes[:size].copy(),pr[:size].copy()
@jit
def route(nodes,pr,row,start,leaves,mass):
 hstack=np.empty(32,np.int32);wstack=np.empty(32);hstack[0]=start;wstack[0]=1.;sp=1;n=0
 while sp:
  sp-=1;h=hstack[sp];w=wstack[sp]
  while nodes[h,0]>=0:
   q=row[nodes[h,0]]
   if q<0:
    hstack[sp]=nodes[h,2];wstack[sp]=w*(1-pr[h]);sp+=1;w*=pr[h];h=nodes[h,3]
   else:h=nodes[h,3] if q==nodes[h,1] else nodes[h,2]
  leaves[n]=h;mass[n]=w;n+=1
 return n
@jit
def assign(X,nodes,pr,starts,est):
 # sparse contributions indexed by version
 buf=np.empty(len(nodes),np.int32);w=np.empty(len(nodes));p=[0];idx=[-1];wei=[0.]
 for i in range(len(X)):
  for t in range(len(starts)):
   if est[t,i]:
    m=route(nodes,pr,X[i],starts[t],buf,w)
    for h in range(m):idx.append(buf[h]);wei.append(w[h])
  p.append(len(idx)-1)
 return np.array(p),np.array(idx[1:],np.int32),np.array(wei[1:])
def cohort(d,ref,tol=.2):
 y,cut=labels(d.p,d.y,d.g,ref,np.arange(len(d.y)),tol)
 ids=ref[y[ref]>=0];ok=support(d.X,d.g,ids)
 xx=d.X.copy()
 for j in range(xx.shape[1]):xx[~ok[j,xx[:,j]],j]=-1
 return dict(ids=ids,labels=y,threshold=cut,X=xx,ok=ok)
def fit(d,c,cfg,seed=20261212):
 ids=c['ids'];groups=np.unique(d.g[ids]);nodes=[];prob=[];est=[];starts=[];n=0
 for t in range(cfg['trees']):
  rng=np.random.default_rng([seed,t]);fit=np.isin(d.g[ids],rng.permutation(groups)[:len(groups)//2])
  a,b=ids[fit],ids[~fit]
  assert not np.intersect1d(d.g[a],d.g[b]).size
  nd,pr=grow(c['X'],d.S,d.g,c['labels'],d.ap,a,c['ok'],np.array(cfg['weights'],float),cfg['depth'],cfg['leaf'],cfg['features'],cfg['mode'],int(rng.integers(2**30)))
  nd[nd[:,0]>=0,2:4]+=n;starts.append(n);n+=len(nd);nodes.append(nd);prob.append(pr)
  e=np.zeros(len(d.g),np.bool_);e[b]=True;est.append(e)
 return pack(c,np.vstack(nodes),np.concatenate(prob),np.array(starts),np.array(est),cfg['shrink'])
def pack(c,nd,pr,st,e,shrink):
 ptr,idx,w=assign(c['X'],nd,pr,st,e)
 return dict(**c,nd=nd,pr=pr,st=st,est=e,ptr=ptr,idx=idx,w=w,shrink=np.array(shrink))
def prefix(m,k):
 n=m['st'][k] if k<len(m['st']) else len(m['nd'])
 return pack({j:m[j] for j in ('ids','labels','threshold','X','ok')},m['nd'][:n],m['pr'][:n],m['st'][:k],m['est'][:k],m['shrink'])
def cfg(mode=1):
 return dict(trees=32,depth=8,features=11,leaf=20,shrink=5,mode=mode,weights=[0,0,0,40,100,20,100] if mode==1 else [1,1,1,1,0,0,0] if mode==4 else [1]*7)
if __name__=='__main__':
 import data,time
 d=data.load();c=cohort(d,np.flatnonzero(d.strict));print(len(c['ids']),flush=True)
 for k in [1,2]:
  t=time.time();m=fit(d,c,cfg(k));print(len(m['nd']),time.time()-t,flush=True)
