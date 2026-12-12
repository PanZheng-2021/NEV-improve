from training import *
def main():
 d=E.init(load());split(d);cfg=read(models/'selection.json')['params']
 rows=[];base=[];control=[];detail=[];stability=[];ranks=[]
 for k in range(5):
  c,ids=sets(d,k);m=F.fit(d,c,cfg);a,ii,p,t=evaluate(d,m,ids)
  rows.append(a);control.extend([dict(model=n,fold=k,**x) for n,x in weak(d,c,ii).items()])
  base.extend([dict(model=n,fold=k,**x) for n,x in baselines(d,c,ii).items()])
  frame=hist(d,ii,t,details=True)[1];frame['fold']=k;detail.append(frame)
  for delta in (1,2):
   mm=F.fit(d,c,cfg,SEED+delta);_,t2=E.predict(d,mm,ii)
   for i,r,s in zip(ii,t,t2):
    x=set(r[:,0])-{-1};y=set(s[:,0])-{-1}
    if x or y:stability.append([d.z.index[i],delta,len(x&y)/max(len(x),len(y)),len(x&y)/len(x|y)])
 print('folds done',flush=True)
 pd.DataFrame(stability,columns=['id','seed_delta','overlap','Jaccard']).to_csv(out/'stability.csv',index=False)
 pd.concat(detail).to_csv(out/'history_cv.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(control).to_csv(out/'history_baselines.csv',index=False)
 pd.DataFrame(base+[dict(model='PS',fold=k,**a) for k,a in enumerate(rows)]).to_csv(out/'classifiers.csv',index=False)
 for name,mask,tol in [('direct15',d.strict,.15),('direct25',d.strict,.25),('allocated',d.strict|d.z.销量来源.eq('重名分配').to_numpy(),.2),('shared',d.z.销量纳入.to_numpy(),.2)]:
  for k in range(5):
   c,ids=sets(d,k,mask,tol);m=F.fit(d,c,cfg)
   a,*_=evaluate(d,m,ids,tol)
   ranks.append(dict(name=name,fold=k,training=len(c['ids']),**a))
  print(name,flush=True)
 pd.DataFrame(ranks).to_csv(out/'sensitivity.csv',index=False)
 # Strictly dated training observations, only prior features. All target series held out.
 dates=d.meta[:,2];a,b=d.pairs.T;temp=[];full=[]
 for year in [2025,2026]:
  cut=year*12+1
  future=(dates[b]>=cut)&(dates[b]<min(cut+12,2026*12+10))&(dates[a]<cut)&d.strict[a]&d.strict[b]
  ids=np.unique(a[future])
  past=copy.copy(d);past.X=d.X.copy();past.X[d.im]=-1
  h=history_inputs(year).loc[d.z.index]
  past.S=np.ascontiguousarray(h.filter(regex='^G').values,float)
  q=h.窗口合计.to_numpy()
  past.y=q/np.clip(cut-dates,1,12)
  data=(d.z.销量来源=='版本直接匹配').to_numpy()&(q>0)&(dates<=cut-4)
  past.single=d.single&(~d.im[:,:,None])
  for j,(k,_) in d.req.items():past.single[d.im[:,k],j]=False
  # Analyses use the same frozen codebook; hold out the target series for each fold.
  rr=[];tt=[]
  for k in range(-1,5):
   test=ids[d.fold[ids]==k]
   if not len(test):continue
   cc=F.cohort(past,np.flatnonzero(data&(d.fold!=k)));mm=F.fit(past,cc,cfg)
   p,t=E.predict(past,mm,test);rr.extend(test[np.isfinite(p)]);tt.extend(t[np.isfinite(p)])
  if not rr:continue
  u=np.unique(np.r_[rr,b[future]]);pred=np.full((len(u),10,2),-1);pred[np.searchsorted(u,rr)]=tt
  eligible=d.pairs[future & np.isin(a,rr)]
  if not len(eligible):continue
  scores,frame=hist(d,u,pred,eligible,True);frame['year']=year;full.append(frame)
  temp.append(dict(year=year,potential=int(future.sum()),replayable=len(eligible),**scores))
 pd.concat(full).to_csv(out/'calendar_pairs.csv',index=False,encoding='utf-8-sig')
 write(out/'temporal.json',temp)
 print(temp)
if __name__=='__main__':main()
