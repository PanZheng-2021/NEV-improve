'use strict';
(()=>{
 const names=['月均销量','整体用车','整车外观','前脸与前灯','车尾与尾灯','侧面与车顶','轮毂造型','内饰','座椅体验','乘坐与装载','操控与动力','悬架与滤震','噪声与隔音','能耗与续航','补能体验','车机与互联','驾辅与泊车','冷暖舒适性','性价比','服务与交付','安全与做工','轮胎体验'];
 const full=j=>j?NEV.aspects['G'+String(j).padStart(2,'0')]:'月均销量';
 const unit=j=>j?' 分':' 辆';
 function fmt(x,j){
  if(x===0)return '0';
  const v=Math.abs(x),digits=j?2:1;
  if(v<.5*10**(-digits))return x>0?'不足 '+(10**(-digits)).toFixed(digits):'下降不足 '+(10**(-digits)).toFixed(digits);
  return (x>0?'+':'−')+v.toFixed(digits);
 }
 const change=a=>Math.abs(a.diff)<(a.j?.005:.05)?'约 0'+unit(a.j):fmt(a.diff,a.j)+unit(a.j),tone=a=>a.diff<0?'minus':'plus';
 function radar(axes){
  const n=axes.length;
  if(n<3)return '<p>有足够参考的提升项少于三项，可在右侧或下方查看数值。</p>';
  const scale=x=>{const p=10**Math.floor(Math.log10(x||1));return [1,2,3,4,5,6,8,10].find(y=>y*p>=x)*p||10*p};
  const s=scale(Math.max(.1,...axes.filter(a=>!a.j).map(a=>Math.abs(a.diff)))),o=scale(Math.max(.01,...axes.filter(a=>a.j).map(a=>Math.abs(a.diff))));
  const pt=(i,r)=>[240+r*Math.sin(i*2*Math.PI/n),208-r*Math.cos(i*2*Math.PI/n)];
  const pts=f=>axes.map((a,i)=>pt(i,f(a)).join(',')).join(' ');
  const distance=a=>70+68*a.diff/(a.j?o:s);
  const svg='<svg viewBox="0 0 480 416" role="img" aria-label="销量与口碑变化雷达图，详细数值见表格">'+
   [138,104,70,35].map(r=>'<polygon points="'+pts(()=>r)+'" fill="'+(r===138?'#f5faf9':'none')+'" stroke="'+(r===70?'#618881':'#d8e6e3')+'" '+(r===70?'stroke-width="1.5" stroke-dasharray="5 3"':'')+'/>').join('')+
   axes.map((_,i)=>'<line x1="240" y1="204" x2="'+pt(i,138)[0]+'" y2="'+pt(i,138)[1]+'" stroke="#d8e6e3"/>').join('')+
   '<polygon points="'+pts(distance)+'" fill="#008674" fill-opacity=".16" stroke="#007965" stroke-width="2.6" stroke-linejoin="round"/>'+
   axes.map((a,i)=>{
    let [x,y]=pt(i,180);const [u,v]=pt(i,distance(a));
    x=Math.max(50,Math.min(430,x));const c=a.diff<0?'#ae4727':'#006b5a';
    return '<circle cx="'+u+'" cy="'+v+'" r="5" fill="'+c+'" stroke="white" stroke-width="2"/><text text-anchor="middle" x="'+x+'" y="'+(y-4)+'" font-size="15.5" fill="#253f45">'+names[a.j]+'</text><text font-size="15.5" font-weight="650" text-anchor="middle" x="'+x+'" y="'+(y+16)+'" fill="'+c+'">'+change(a)+'</text>';
   }).join('')+'</svg>';
  return svg+'<div class="legend">虚线表示不变，向外为提升，向内为下降。<br>外圈刻度　'+(axes[0].j?'':'销量 +'+Number(s.toPrecision(3))+' 辆　·　')+'口碑 +'+Number(o.toPrecision(3))+' 分</div>';
 }
 function draw(rows,changes){
  const sale=rows.find(a=>a.j===0),rated=rows.filter(a=>a.j).sort((a,b)=>b.diff-a.diff);
  const related=new Set(Object.keys(changes).flatMap(k=>dict[k].aspects.map(s=>Number(s.slice(1)))));
  const good=rated.filter(a=>a.diff>=.005),bad=rated.filter(a=>a.diff<=-.005);
  const top=good.slice(0,7),axes=sale?[sale,...top]:top,missing=Array.from({length:22},(_,j)=>j).filter(j=>!rows.some(a=>a.j===j));
  if(!rows.length)return '<p>与这套调整相似的车型较少，暂时无法比较销量和口碑。你仍可以查看整套方案的评分。</p>';
  const row=(a,long=false)=>'<tr><th scope="row">'+esc(long?full(a.j):names[a.j])+(related.has(a.j)?'<small>相关</small>':'')+'</th><td>'+a.before.toFixed(a.j?2:1)+'</td><td>'+a.after.toFixed(a.j?2:1)+'</td><td class="'+tone(a)+'">'+change(a)+'</td>'+(long?'<td>'+a.refs.join(' / ')+'</td>':'')+'</tr>';
  const table=(data,all=false)=>'<table><thead><tr><th>维度</th><th>原配置参考</th><th>新方案参考</th><th>差值</th>'+(all?'<th>参考版本数<br>原 / 新</th>':'')+'</tr></thead><tbody>'+data.map(a=>row(a,all)).join('')+'</tbody></table>';
  const relevant=rated.filter(a=>related.has(a.j));
  const key=relevant[0]||good[0];
  const headline=(sale?'参考月均销量 '+change(sale):'销量参考不足')+'　·　'+(key?(relevant.length?'相关口碑 · ':'口碑对比 · ')+full(key.j)+' '+change(key):'口碑参考不足');
  const warning=bad.length?'另有 '+bad.length+' 项口碑较低，差距最大的是'+full(bad.at(-1).j)+'（'+change(bad.at(-1))+'）。':'';
  return '<div class="takeaway">'+esc(headline)+'<div class="scopeNote">对比同价位相似车型。“相关”标出与所选配置直接对应的口碑，其他差异可能来自车型本身。</div></div><div class="insightGrid"><div>'+radar(axes)+'</div><div>'+(axes.length?table(axes):'')+
   '<p class="sub">口碑按百分制比较，展示提升最大的 '+top.length+' 项。'+(missing.length?missing.length+' 项资料不足。':'')+'</p>'+(warning?'<p class="caution">'+esc(warning)+'</p>':'')+'</div></div>'+
   '<details id="allOutcomes"><summary>查看全部 21 项口碑与销量对比</summary><div class="scrollTable">'+table(sale?[sale,...rated]:rated,true)+'</div>'+(missing.length?'<p>参考不足　'+esc(missing.map(full).join('、'))+'</p>':'')+'<p class="sub">参考版本数按调整前后分别去重。不同方面的评价数量不同。差值根据未四舍五入的分数计算。</p></details>'+
   '<p class="caption">整车评分衡量销量达到同价位中位数的表现，月均销量比较具体辆数，两者可能方向不同。各项差值单独估算，不能相加或直接推算本车改款收益。</p>';
 }
 let request=0;
 $('insights').addEventListener('close',()=>request++);
 $('inspect').onclick=async()=>{
  if(!plan)return;
  const seq=++request,p=plan;
  txt('whichPlan',$('name').textContent+'　·　'+titleFor(active)+'　·　'+Object.keys(selected).length+' 项调整');
  txt('compareBody','正在比较同价位车型的销量与口碑…');$('insights').showModal();$('insights').scrollTop=0;
  try{
   const rows=await NEVLocal.details(car,veh,catalog,dict,p.changes);
   if(request===seq&&plan===p)html('compareBody',draw(rows,p.changes));
  }catch(err){if(request===seq)txt('compareBody','未能读取完整的对比资料，请检查应用文件是否解压完整。')}
 };
})();
