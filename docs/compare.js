'use strict';
// Compare outcomes for the same two sets of reference vehicles on each contributing tree.
// Keep only observed pairs. Unsupported comparisons are absent, never treated as neutral ratings.
function NEVCompare({M,pairs,weights,T,orig},data){
 const touched=new Map(),pool=[];
 for(const side of orig)for(const [leaf] of side)touched.set(leaf.id,[]);
 for(const pair of pairs)for(const side of pair)for(const [leaf] of side)touched.set(leaf.id,[]);
 for(const [r,g,w] of weights){
  if(!data[r]||data[r].length!==22)throw Error('资料不完整');
  pool.push([r,g,w]);
  for(let z=M.ptr[r];z<M.ptr[r+1];z++){
   const rows=touched.get(M.idx[z]);if(rows)rows.push([r,g,w*M.w[z]]);
  }
 }
 const results=[];
 for(let j=0;j<22;j++){
  const metric=r=>data[r][j]==null?null:j===0?data[r][j]:50*(1+data[r][j]);
  let den=0,num=0;
  for(const [r,,w] of pool){const y=metric(r);if(y!=null){den+=w;num+=w*y}}
  if(!den)continue;
  const prior=num/den;
  let variance=0;
  for(const [r,,w] of pool){const y=metric(r);if(y!=null)variance+=w*(y-prior)**2}
  const sd=Math.sqrt(variance/den),cache=new Map(),seen=[new Set(),new Set()],groups=[new Set(),new Set()];
  function local(id){
   if(cache.has(id))return cache.get(id);
   let mass=0,total=0;const gmass=new Map(),records=[];
   for(const [r,g,w] of touched.get(id)){
    const y=metric(r);if(y==null||w<=0)continue;
    mass+=w;total+=w*y;gmass.set(g,(gmass.get(g)||0)+w);records.push([r,g]);
   }
   if(!mass)return null;
   let sq=0;for(const m of gmass.values())sq+=m*m;
   const ess=mass*mass/sq;
   const result={records,v:(ess*total/mass+M.shrink*prior)/(ess+M.shrink)};
   cache.set(id,result);return result;
  }
  let base=0;
  for(const side of orig)for(const [leaf,w] of side)base+=w*(local(leaf.id)?.v??prior)/T;
  let before=0,after=0,n=0;
  for(const pair of pairs){
   const compare=pair.map(side=>side.map(([leaf,w])=>[local(leaf.id),w]));
   if(compare.some(side=>side.some(([q])=>!q)))continue;
   const vals=compare.map((side,h)=>side.reduce((z,[q,w])=>{
    for(const [r,g] of q.records){seen[h].add(r);groups[h].add(g)}
    return z+q.v*w;
   },0));
   before+=vals[0]-prior;after+=vals[1]-prior;n++;
  }
  if(!n||seen.some(x=>x.size<5)||groups.some(x=>x.size<3))continue;
  // Unsupported or unchanged trees keep the same value on both sides.
  const diff=(after-before)/T;
  results.push({j,before:base,after:base+diff,diff,n,sd,
   refs:seen.map(x=>x.size),series:groups.map(x=>x.size)});
 }
 return results;
}
