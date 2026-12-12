'use strict';
// Port of Session.paths/packages/combine. An edit is encoded as 8*feature index + level.
// The static masks contain training support, local availability and fixed hardware limits.
// Prerequisites and exclusions must be checked on the whole resulting vehicle.
function NEVSearch({M,car,dict,at,base,mask}){
 const fs=Object.values(dict).sort((a,b)=>a.j-b.j),x=car.values.slice(),T=M.st.length;
 if(!mask||mask.length!==fs.length)throw Error('缺少本车可选配置文件。');
 const permitted=fs.map((_,j)=>mask.charCodeAt(j)-64);
 const req=fs.map(f=>{const r=M.req[f.id];return r?[dict[r[0]].j,r[1]]:null});
 const groups=M.excl.map(g=>g.map(k=>dict[k].j));
 const single=permitted.map((m,j)=>req[j]&&x[req[j][0]]<req[j][1]?0:m);
 const key=e=>fs[e>>3].id;
 const order=(a,b)=>a-b;
 const nd=M.nd,pr=M.pr,leaves=new Float64Array(nd.length);
 for(let h=0;h<nd.length;h++)if(nd[h][0]<0){const l=at(h);leaves[h]=l.ess?l.score:NaN}
 function walk(h){
  while(nd[h][0]>=0){
   const node=nd[h],v=x[node[0]];
   if(v<0)return pr[h]*walk(node[3])+(1-pr[h])*walk(node[2]);
   h=node[v===node[1]?3:2];
  }
  return leaves[h];
 }
 const orig=M.st.map(walk);
 function apply(ch){for(const e of ch)x[e>>3]=e&7}
 function reset(ch){for(const e of ch)x[e>>3]=car.values[e>>3]}
 function legal(ch){
  apply(ch);
  const ok=ch.every(e=>{
   const j=e>>3,r=req[j];
   return (permitted[j]&(1<<(e&7)))&&(!r||x[r[0]]>=r[1]);
  })&&!groups.some(g=>g.filter(j=>x[j]!==car.values[j]).length>1);
  reset(ch);return ok;
 }
 function gain(ch,isolated=false){
  apply(ch);
  let score=0;
  for(let i=0;i<T;i++){
   if(!Number.isFinite(orig[i]))continue;
   const diff=walk(M.st[i])-orig[i];
   if(Number.isFinite(diff)&&(!isolated||Math.abs(diff)>1e-12))score+=diff;
  }
  reset(ch);return score/T;
 }
 const paths=[],diffs=new Map();
 // Same order as the Python depth-first traversal: yes child first.
 function visit(h,t,tests){
  const [j,v,no,yes]=nd[h];
  if(j>=0){
   if(x[j]<0)return;
   visit(yes,t,tests.concat([[j,v,true]]));visit(no,t,tests.concat([[j,v,false]]));return;
  }
  if(!Number.isFinite(leaves[h])||leaves[h]<=t)return;
  const wanted=new Set(tests.filter(([q,a,y])=>(x[q]===a)!==y).map(z=>z[0]));
  if(!wanted.size||wanted.size>10)return;
  const ch=[];
  for(const q of wanted){
   let pick=-1,top=-Infinity;
   for(let a=0;a<6;a++)if((single[q]&(1<<a))&&tests.every(([k,b,y])=>k!==q||((a===b)===y))){
    const e=8*q+a;if(!diffs.has(e))diffs.set(e,gain([e],true));
    if(diffs.get(e)>top){pick=e;top=diffs.get(e)}
   }
   if(pick<0)return;
   ch.push(pick);
  }
  if(legal(ch))paths.push(ch.sort(order));
 }
 function originalScore(h){
  const [j,v,no,yes]=nd[h];
  if(j<0)return at(h).score;
  if(x[j]<0)return pr[h]*originalScore(yes)+(1-pr[h])*originalScore(no);
  return originalScore(x[j]===v?yes:no);
 }
 for(let i=0;i<T;i++){
  const root=M.st[i],threshold=originalScore(root);
  // Only higher-scoring supported target leaves qualify.
  visit(root,threshold,[]);
 }
 const packages=[];
 for(const [k,[p,min]] of Object.entries(M.req)){
  const j=dict[k].j,q=dict[p].j;
  if(x[q]<0||x[q]>=min||x[j]<0)continue;
  for(const v of fs[j].allowed[x[j]]){
   const ch=[8*j+v,8*q+min].sort(order);if(legal(ch))packages.push(ch);
  }
 }
 const seeds=[...packages,...paths];
 function run({limit,cap,frozen}){
  if(!Number.isInteger(limit)||limit<1||limit>10||!(cap>0&&cap<=10))throw Error('自动搭配参数范围错误');
  const locked=new Set(frozen),initial=seeds.filter(ch=>ch.every(e=>!locked.has(key(e))));
  const pool=new Set(car.options.filter(a=>!locked.has(a.field)).map(a=>dict[a.field].j*8+a.value));
  for(const ch of initial)for(const e of ch)pool.add(e);
  const edits=[...pool].sort(order);
  const maxGain=cap*base+1e-10;
  let previous=[{ch:[],value:0}],best=null;
  const winners=[];
  for(let k=1;k<=limit;k++){
   const candidates=new Map();
   for(const ch of initial)if(ch.length===k)candidates.set(ch.join(','),{ch,parent:-1});
   for(const {ch,value} of previous){
    for(const e of edits){
     if(ch.some(a=>(a>>3)===(e>>3)))continue;
     const next=[...ch,e].sort(order),id=next.join(',');
     if(candidates.has(id)&&candidates.get(id).parent<=value)continue;
     if(legal(next))candidates.set(id,{ch:next,parent:value});
    }
   }
   const ranked=[];
   for(const {ch,parent} of candidates.values()){
    const value=gain(ch);
    if(value>Math.max(0,parent)+1e-10&&value<=maxGain)ranked.push({ch,value});
   }
   previous=ranked.sort((a,b)=>b.value-a.value).slice(0,30);
   if(previous.length&&(!best||previous[0].value>best.value))best=previous[0];
   if(limit===6&&best&&winners.at(-1)!==best)winners.push(best);
  }
  if(!best)throw Error('上限内未找到可用组合');
  function prune(best){
   while(best.ch.length>1){
    let smaller=null;
    for(let n=0;n<best.ch.length;n++){
     const ch=best.ch.filter((_,i)=>i!==n);
     if(!legal(ch))continue;
     const value=gain(ch);
     if(value>=best.value-1e-10&&value<=maxGain&&(!smaller||value>smaller.value))smaller={ch,value};
    }
    if(!smaller)break;best=smaller;
   }
   return best;
  }
  if(limit===6){
   const plans=winners.map(prune);
   const threshold=0.9*Math.max(...plans.map(p=>p.value));
   best=plans.filter(p=>p.value>=threshold).sort((a,b)=>a.ch.length-b.ch.length||b.value-a.value)[0];
  }else best=prune(best);
  return Object.fromEntries(best.ch.map(e=>[key(e),e&7]));
 }
 return run;
}
