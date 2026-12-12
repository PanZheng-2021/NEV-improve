/* NEV Improve — same paired leaf comparison as src/recommend.py.
   Only accept choices exposed by the current vehicle's legal suggestions or packages. */
'use strict';
const NEVLocal=(()=>{
 const sum=a=>a.reduce((x,y)=>x+y,0), round=(x,n)=>Number(x.toFixed(n));
 let context, modelPromise, drawCache=new Map();
 function script(path,key){
  return new Promise((resolve,reject)=>{
   const el=document.createElement('script');
   el.src=path;
   el.onload=()=>{const data=window[key];el.remove();resolve(data)};
   el.onerror=()=>{el.remove();reject(Error('未找到本地评分文件，请解压完整应用后重试。'))};
   document.head.appendChild(el);
  });
 }
 function setup(M,car,catalog,dict,resamples){
  const i=catalog.findIndex(row=>row[0]===car.id),meta=M.meta,price=catalog[i][5],series=catalog[i][6];
  const total=new Map(),peaks=new Map(),rows=[];
  for(const r of M.ids){
   const [, , , , ,p,g]=catalog[r];
   if(g===series||p<price*.8||p>price*1.2)continue;
   let penalty=Math.abs(p-price)/(.2*price);
   for(let f=0;f<5;f++){
    if(meta[i][f]==null||meta[r][f]==null)continue;
    penalty+=Math.min(1,Math.abs(meta[i][f]-meta[r][f])/[1,1,60,600,400][f])*(f===0?.45:.22);
   }
   const w=Math.exp(-penalty);
   total.set(g,(total.get(g)||0)+w);peaks.set(g,Math.max(peaks.get(g)||0,w));rows.push([r,g,w]);
  }
  const groups=Array.from(total.keys()).sort((a,b)=>a-b),ng=groups.length;
  if(!resamples||ng!==car.series||rows.length!==car.peers)throw Error('本地模型与当前车型数据版本不一致。');
  const sample=atob(resamples),draw=new Uint8Array(200*ng);
  if(sample.length*2!==draw.length)throw Error('抽样数据不完整。');
  for(let n=0;n<sample.length;n++){const x=sample.charCodeAt(n);draw[2*n]=x>>4;draw[2*n+1]=x&15}
  const ix=new Map(groups.map((g,j)=>[g,j])),leaves=new Map();
  let mass=0,pos=0;
  const all=new Float64Array(ng),high=new Float64Array(ng);
  for(const [r,g,a] of rows){
   const w=a*peaks.get(g)/total.get(g),h=ix.get(g),y=M.labels[r];
   mass+=w;pos+=w*y;all[h]+=w;high[h]+=w*y;
   for(let z=M.ptr[r];z<M.ptr[r+1];z++){
    const leaf=M.idx[z],v=w*M.w[z];
    if(!leaves.has(leaf))leaves.set(leaf,new Map());
    const sub=leaves.get(leaf);
    if(!sub.has(h))sub.set(h,[0,0]);
    const rec=sub.get(h);rec[0]+=v;rec[1]+=v*y;
   }
  }
  const prior=pos/mass,post=new Float64Array(200),cache=new Map();
  for(let b=0;b<200;b++){
   let den=0,num=0;
   for(let h=0;h<ng;h++){const k=draw[b*ng+h];den+=k*all[h];num+=k*high[h]}
   post[b]=den?num/den:prior;
  }
  function at(id){
   if(cache.has(id))return cache.get(id);
   const sub=leaves.get(id);
   if(!sub)return {id,ess:0,score:prior};
   const groups=[...sub].sort((a,b)=>a[0]-b[0]);
   let den=0,num=0,sq=0;
   for(const [h,[w,v]] of groups){den+=w;num+=v;sq+=w*w}
   const ess=den*den/(sq+1e-25),alpha=ess/(ess+M.shrink);
   let samples;
   function bootstrap(){
   if(samples)return samples;
   const boot=new Float64Array(200);
   for(let b=0;b<200;b++){
    let a=0,p=0;
    for(const [h,[w,v]] of groups){const k=draw[b*ng+h];a+=k*w;p+=k*v}
    boot[b]=a?alpha*p/a+(1-alpha)*post[b]:NaN;
   }
   samples=boot;return samples;
   }
   const info={id,ess,score:(ess*num/den+M.shrink*prior)/(ess+M.shrink),get boot(){return bootstrap()}};
   cache.set(id,info);return info;
  }
  function route(x,root){
   const result=[];
   function visit(id,w){
    const [j,v,left,right]=M.nd[id];
    if(j<0){result.push([at(id),w]);return}
    if(x[j]<0){visit(right,w*M.pr[id]);visit(left,w*(1-M.pr[id]))}
    else visit(x[j]===v?right:left,w);
   }
   visit(root,1);return result;
  }
  const orig=M.st.map(t=>route(car.values,t)),T=M.st.length;
  const allow=new Set();
  for(const opt of [...car.options,...Object.values(car.plans)])for(const [k,v] of Object.entries(opt.changes))allow.add(k+'='+v);
  const value=path=>sum(path.map(([leaf,w])=>leaf.score*w));
  const base=sum(orig.map(value))/T;
  if(Math.abs(base-car.base)>1e-8)throw Error('本地计算基准与车型不符，请确认模型版本。');
  let search;
  return {id:car.id,comparisons(changes){
   const x=car.values.slice(),pairs=[],weights=[];
   for(const [k,v] of Object.entries(changes))x[dict[k].j]=v;
   for(let t=0;t<T;t++){
    const b=orig[t],a=route(x,M.st[t]);
    if([...a,...b].every(([leaf])=>leaf.ess>0)&&Math.abs(value(a)-value(b))>=1e-12)pairs.push([b,a]);
   }
   for(const [r,g,a] of rows)weights.push([r,g,a*peaks.get(g)/total.get(g)]);
   return {M,pairs,weights,T,orig};
  },score(request){
   const {frozen,limit,cap}=request,x=car.values.slice();
   let changes=request.changes;
   // Reuse the published selection for an unchanged preset. The checks and
   // paired scoring below still run, including for this branch.
   const preset=request.auto&&cap===.2&&!frozen.length&&[3,6,10].includes(limit)&&car.plans?.[limit];
   if(preset){
    changes={...preset.changes};
   }else if(request.auto){
    if(!search)search=NEVSearch({M,car,dict,at,base,mask:window.NEVChoices[car.id]});
    changes=search(request);
   }
   const keys=Object.keys(changes);
   if(!Number.isInteger(limit)||limit<1||limit>212||!(cap>0&&cap<=10))throw Error('请检查修改数量和增益上限。');
   if(keys.length>limit)throw Error('当前方案超过最大修改数');
   if(!keys.length)throw Error('请至少选择一项');
   for(const k of keys){
    const mask=window.NEVChoices?.[car.id],v=changes[k];
    if(!dict[k]||frozen.includes(k)||!Number.isInteger(v)||v<0||v>=dict[k].values.length||
      !(mask?((mask.charCodeAt(dict[k].j)-64)&(1<<v)):allow.has(k+'='+v)))throw Error('请使用本车可选且未冻结的档位。');
    x[dict[k].j]=changes[k];
   }
   for(const k of keys){
    if(!M.req[k])continue;
    const [other,min]=M.req[k];
    if(x[dict[other].j]<min)throw Error(dict[k].name+'需先具备'+dict[other].name+' · '+dict[other].values[min]);
   }
   for(const group of M.excl)if(group.filter(k=>keys.includes(k)).length>1)throw Error('双色车身和异色车顶不可重复计入');
   const support=[],diffs=new Float64Array(200);
   let gain=0,changed=0;
   for(let t=0;t<T;t++){
    const before=orig[t],after=route(x,M.st[t]),change=value(after)-value(before);
    if(Math.abs(change)<1e-12)continue;
    changed++;
    const e=Math.min(...[...before,...after].map(([leaf])=>leaf.ess));
    if(e<=0)continue;
    support.push(e);gain+=change;
    for(let b=0;b<200;b++){
     let diff=0;
     for(const [leaf,w] of before)diff-=leaf.boot[b]*w;
     for(const [leaf,w] of after)diff+=leaf.boot[b]*w;
     if(Number.isFinite(diff))diffs[b]+=diff/T;
    }
   }
   if(!support.length)throw Error('没有同时支持改前、改后评分的可比样本');
   support.sort((a,b)=>a-b);diffs.sort();
   const trees=support.length,ess=(support[trees>>1]+support[(trees-1)>>1])/2;
   const rate=diffs.filter(v=>v>1e-10).length/200,q10=.1*diffs[19]+.9*diffs[20];
   const imputed=keys.some(k=>car.imputed.includes(dict[k].j));
   let rank=rate>=.9&&q10>0&&trees>=5&&ess>=5?2:rate>=.7&&trees>=3&&ess>=3?1:0;
   if(imputed)rank=Math.max(0,rank-1);
   const delta=round(gain/T,10),relative=base>=.01?round(gain/T/base,9):null;
   const ease=sum(keys.map(k=>({A:1,B:.65,C:.35})[dict[k].grade]))/keys.length;
   const priority=100*Math.max(0,delta)/(Math.max(0,delta)+.01)*(.4+.2*rate+.15*Math.min(1,trees/5)+.15*Math.min(1,round(ess,2)/5)+.1*ease)*(imputed?.85:1);
   return {changes,version_id:car.id,base:car.base,delta,relative,after:round(base+gain/T,10),priority:round(priority,1),above_cap:relative>cap,trees,changed,rate,ess:round(ess,2),q10:round(q10,8),strength:['弱','中','强'][rank],imputed};
  }};
 }
 async function getContext(car,veh,catalog,dict){
  if(context?.id!==car.id){
   if(!modelPromise)modelPromise=script('local/model.js','NEVForest').catch(e=>{modelPromise=null;throw e});
   const group=veh[6];
   if(!drawCache.has(group)){
    if(drawCache.size>=3)drawCache.delete(drawCache.keys().next().value);
    drawCache.set(group,script('local/b'+group+'.js','NEVDraws').catch(e=>{drawCache.delete(group);throw e}));
   }
   const [model,records]=await Promise.all([modelPromise,drawCache.get(group)]);
   context=setup(model,car,catalog,dict,records[car.id]);
  }
  return context;
 }
 let choices;
 async function evaluate(car,veh,catalog,dict,request){
  if(!choices)choices=script('local/choices.js','NEVChoices').catch(e=>{choices=null;throw e});
  const [ctx]=await Promise.all([getContext(car,veh,catalog,dict),choices]);
  return ctx.score(request)
 }
 let outcomes;
 async function details(car,veh,catalog,dict,changes){
  if(!outcomes)outcomes=script('local/outcomes.js','NEVOutcomes').catch(e=>{outcomes=null;throw e});
  const [ctx,data]=await Promise.all([getContext(car,veh,catalog,dict),outcomes]);
  return NEVCompare(ctx.comparisons(changes),data);
 }
 return {evaluate,setup,details};
})();
