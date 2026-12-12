'use strict';
const $=id=>document.getElementById(id), html=(id,x)=>$(id).innerHTML=x,txt=(id,x)=>$(id).textContent=x;
const esc=s=>String(s??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const {catalog,features}=NEV, dict=Object.fromEntries(features.map((f,j)=>[f.id,{...f,j}]));
let veh,car,angle=0,selected={},locks=new Set(),choice={},plan=null,scope='all',token=0,pending=0;
let active='',past=[],openRow='',schedule,vehicleGroup;
const labels={C01:'无钥匙进入',C03:'车身颜色数量',C04:'双色车身',C24:'内饰配色数量',C39:'驾驶模式数量',C53:'对外放电功率',C58:'高级语音功能',C63:'智能驾驶辅助',C67:'驻车雷达',V09:'异色车顶',V10:'侧裙深色装饰',V11:'后视镜深色装饰',V17:'溜背式车顶',V18:'轮圈辐条或图案组数',V28:'轮圈开孔程度',V34:'轮圈配色',X088:'定速巡航'};
const clean=s=>s.replace(/^[0-9＋a-z]+ /,'').replaceAll('_',' · ').replace(/（候选）|（任一）/g,'');
const plain=k=>labels[k]||(dict[k].name.startsWith('12 V')?'12 V电源接口':clean(dict[k].name)),nameOf=k=>esc(plain(k));
const old=k=>car.values[dict[k].j];
const value=(k,v)=>v<0?'待确认':({'有':'配备','无':'未配备','3项全':'全部 3 项','深单色':'深色单色','浅单色':'浅色单色','多色·线状对比':'多色线条','多色·块状':'多色色块'}[dict[k].values[v]]||dict[k].values[v]);
const val=(k,v)=>esc(value(k,v)), stage=k=>dict[k].scope==='year'?'年款改进':'现款升级';
const gain=a=>a.relative==null?(a.delta*100).toFixed(3)+' 分':(a.relative>0?'+':'')+(a.relative*100).toFixed(Math.abs(a.relative)<.0001?4:2)+'%';
function support(a,kind){
 const [low,high]=NEVSupport[kind],s=+((.4*a.rate+.06*Math.min(a.trees,5)+.06*Math.min(a.ess,5))*(a.imputed?.85:1)).toFixed(9);
 return s>=high?'强':s>=low?'中':'弱';
}
const titleFor=k=>({'3':'精简方案','6':'均衡方案','10':'综合方案',over:'扩展方案',path:'最少改动备选',auto:'按偏好搭配',manual:'自选方案'})[k];
function note(s){txt('hint',s);$('hint').hidden=!s}
const options=(id,a,v)=>{html(id,a.map(([x,s])=>'<option value="'+esc(x)+'">'+esc(s)+'</option>').join(''));if(a.some(i=>i[0]==v))$(id).value=v};
function choose(seed){
 let a=catalog;
 for(const [id,j] of [['brand',1],['series',2],['year',3]]){
  const v=seed?seed[j]:$(id).value,keys=[...new Set(a.map(i=>i[j]))].sort((x,y)=>j===3?y-x:x.localeCompare(y,'zh'));
  options(id,keys.map(x=>[x,x+(j===3?' 款':'')]),v);a=a.filter(i=>i[j]==$(id).value);
 }
 const label=x=>x[4].split(' 电机 ').pop()+' · '+(x[5]/1e4).toFixed(2)+'万';
 options('version',a.map(x=>[x[0],label(x)+(a.filter(y=>label(x)===label(y)).length>1?' · '+x[0].split(':').pop():'')]),seed?seed[0]:$('version').value);
 load();
}
function load(){
 const row=catalog.find(i=>i[0]===$('version').value),mark=++token;
 $('visit').hidden=true;$('visit').removeAttribute('href');
 pending++;clearTimeout(schedule);$('app').hidden=true;$('export').disabled=true;$('specBtn').disabled=true;
 $('primary').ticket=null;$('primary').style.visibility='hidden';txt('status','正在载入车型…');const s=document.createElement('script');
 s.src='data/s'+row[6]+'.js?v=204';
 s.onload=()=>{
  s.remove();if(mark!==token)return;
  vehicleGroup=window.CARS;car=vehicleGroup[row[0]];veh=row;
  if(!car){txt('status','暂无该版本的配置资料。');return}
  txt('status','');$('app').hidden=false;$('specBtn').disabled=false;
  const url=window.NEVLinks?.[car.id];
  if(url){$('visit').href=url;$('visit').hidden=false}
  locks.clear();past=[];selected={};choice={};angle=0;openRow='';scope='all';$('type').value='all';
  $('max').value=6;$('cap').value=20;
  txt('name',(row[4].startsWith(row[1]+' '+row[1])?row[4].slice(row[1].length+1):row[4]).replace(/ EV (\d{4}) EV 电机 /,' $1 · ').replace(' EV 电机 ',' · '));
  txt('meta',[car.body,car.seats?car.seats+' 座':'',car.launch?.replace('-',' 年 ')+' 月上市',car.reviews?car.reviews+' 条车主评价':''].filter(Boolean).join('　·　'));
  txt('price',(row[5]/1e4).toFixed(2)+' 万元');txt('count',new Set(car.options.map(a=>a.field)).size+' 项');txt('peer',car.series+' 个车系');
  $('desc').hidden=!car.reference&&car.base!=null;
  txt('desc',car.base==null?'同价位的可比车型较少，当前可查阅原车配置和图片，暂不提供评分。':'本版本的销售资料有限，方案主要参考同价位的其他车型。');
  for(const el of $('limits').children){
   const k=el.dataset.k,a=car.plans[k];
   el.disabled=!a;el.innerHTML='<strong>'+titleFor(k).slice(0,2)+'</strong><small>'+(a?Object.keys(a.changes).length+' 项':'—')+'</small><b>'+(a?a.priority.toFixed(1)+' 分':'暂无')+'</b>';
  }
  $('currentOnly').checked=false;$('functionalOnly').checked=false;
  $('moreOptions').open=false;setupColors();otherPlans();preset(car.plans['6']?'6':'3',false);
 };
 s.onerror=()=>{if(mark===token)txt('status','未找到车型资料，请解压完整应用后再打开。')};document.body.append(s);
}
function specs(){
 const q=$('findSpec').value.trim().toLowerCase();
 html('all',features.filter(f=>(plain(f.id)+value(f.id,old(f.id))).toLowerCase().includes(q)).map(f=>'<div class="between"><span>'+nameOf(f.id)+'</span><strong>'+val(f.id,old(f.id))+(car.imputed.includes(f.j)?'（待确认）':'')+'</strong></div>').join('')||'<p>未找到匹配的配置。</p>');
}
$('specBtn').onclick=()=>{txt('specName',$('name').textContent);$('findSpec').value='';specs();$('specs').showModal()};
$('findSpec').oninput=specs;
let palette=[],colorIndex=0,initialColors=[],otherColors=[];
function setupColors(){
 initialColors=Object.entries(car.palettes||{原车图:car.images});
 const seen=new Set(initialColors.map(a=>a[0]));
 otherColors=[];
 const pool=catalog.filter(v=>v[6]===veh[6]&&v[3]===veh[3]&&v[1]===veh[1]&&v[2]===veh[2]&&v[0]!==veh[0]).sort((a,b)=>Math.abs(a[5]-veh[5])-Math.abs(b[5]-veh[5]));
 for(const entry of pool){
  for(const [name,pics] of Object.entries(vehicleGroup[entry[0]]?.palettes||{})){
   if(!name||name==='原车图'||seen.has(name)||pics.length!==8||pics.some(p=>p[4]!==name||!['本版本','同系参考'].includes(p[2])))continue;
   seen.add(name);
   otherColors.push([name+' *',pics.map(x=>[x[0],x[1],'其他版本参考',x[3],x[4]])]);
  }
 }
 $('morePaint').hidden=otherColors.length===0;$('otherPaint').checked=false;
 palette=initialColors;colorIndex=0;picture(0);
}
$('otherPaint').onchange=()=>{
 const pos=palette[colorIndex][1][angle][0];
 palette=$('otherPaint').checked?initialColors.concat(otherColors):initialColors;
 if(colorIndex>=palette.length)colorIndex=0;
 picture(Math.max(0,palette[colorIndex][1].findIndex(x=>x[0]===pos)));
};
function fitPhoto(img){
 if(img.dataset.quality==='loading'||!img.naturalWidth||!img.parentElement.clientWidth||!img.getAttribute('src'))return;
 const W=img.parentElement.clientWidth,H=img.parentElement.clientHeight;
 const file=img.dataset.file;
 const [cx,cy,fw,fh]=window.NEVBounds?.[file]||[.5,.5,1,1];
 const zoom=Math.min(.94*W/(fw*img.naturalWidth),.91*H/(fh*img.naturalHeight),2.6*W/img.naturalWidth);
 const w=img.naturalWidth*zoom,h=img.naturalHeight*zoom;
 Object.assign(img.style,{width:w+'px',height:h+'px',left:(W/2-cx*w)+'px',top:(H/2-cy*h)+'px',visibility:'visible'});
}
for(const k of ['primary','largeImg']){
 const img=$(k);img.onload=()=>fitPhoto(img);
 new ResizeObserver(()=>fitPhoto(img)).observe(img.parentElement);
}
function fillPhoto(img,file,alt){
 NEVPhotos.show(img,file,alt,fitPhoto);
}
function changeColor(i){
 const pos=palette[colorIndex][1][angle]?.[0];colorIndex=i;
 picture(Math.max(0,palette[i][1].findIndex(x=>x[0]===pos)));
}
function colorMenu(id){
 const el=$(id);el.hidden=palette.length<2;
 if(el.hidden){el.replaceChildren();return}
 el.innerHTML='<span>实拍配色</span>'+palette.map(([color,pics],i)=>'<button class="'+(i===colorIndex?'on':'')+'" aria-pressed="'+(i===colorIndex)+'" title="'+esc(pics[0][2])+' · '+pics.length+' 个视角" onclick="changeColor('+i+')">'+esc(color==='原车图'?'默认配色':color)+'</button>').join('');
}
function picture(n){
 const [color,a]=palette[colorIndex];if(!a.length)return;
 angle=(n+a.length)%a.length;const [pos,file,kind,platform,actual]=a[angle];
 fillPhoto($('primary'),file,veh[4]+' '+color+' '+pos);
 html('angles',a.map(([p,f],i)=>'<button aria-label="'+esc(p)+'" title="'+esc(p)+'" class="'+(angle===i?'on':'')+'" onclick="picture('+i+')">'+(window.NEVFallback?'<span>'+esc(p)+'</span>':'<img src="cars/'+f+'" alt="'+esc(p)+'">')+'</button>').join(''));
 const credit=pos+'　'+(angle+1)+' / '+a.length+(kind==='本版本'?'':'　·　'+kind)+'　·　'+({dongchedi:'懂车帝',autohome:'汽车之家',yiche:'易车'}[platform]||platform)+(actual?'　·　'+actual:'')+(kind==='其他版本参考'?'　* 非所选版本，外观细节可能不同':'');
 txt('credit',credit);colorMenu('colors');
 if($('viewer').open){
  txt('bigCaption',credit);fillPhoto($('largeImg'),file,veh[4]+' '+color+' '+pos);colorMenu('bigColors');
 }
}
$('enlarge').onclick=()=>{$('viewer').showModal();picture(angle)};
$('closeView').onclick=()=>$('viewer').close();
$('viewer').onkeydown=e=>{if(e.key==='ArrowLeft')picture(angle-1);if(e.key==='ArrowRight')picture(angle+1)};
$('leftView').onclick=()=>picture(angle-1);$('rightView').onclick=()=>picture(angle+1);
function detail(k,a){
 const f=dict[k],other=f.advisory.map(clean);
 let why='在同价位的 '+car.peers.toLocaleString('zh-CN')+' 个参考版本中，有 '+a.target_n+' 个版本采用这一配置，涉及 '+a.target_series+' 个车系。';
 const tips={X012:'无需在本方案中同步更换座椅材质。可重点试坐，比较包覆感和长途舒适性。',C05:'可以先对比运动套件与现有外观的偏好，再决定是否作为选装包。',C24:'可先用配色样板测试用户偏好，再确定要提供的颜色。',C03:'建议先比较目标用户的颜色偏好，再决定新增哪些车漆。图片中的配色仅供参考。',V34:'建议将轮圈与现有车身配色放在一起比较。',C63:'请先确认这款车能否支持相应的驾驶辅助功能。',X114:'建议结合后排乘坐需求，评估腰部支撑的舒适性。'};
 const tip=tips[k]||(other.length?'建议同时确认'+other.slice(0,3).join('、')+'是否匹配。':f.visual?'可先对比不同外观方案，再确认目标用户的偏好。':'');
 return '<div class="more"><p><b>同价位参考</b>　'+why+'</p><p><b>改动范围</b>　'+(a.imputed?'当前配置需向厂商确认。':'')+'单独调整'+nameOf(k)+'时，其他项目保持原样。'+esc(tip)+'</p><label class="check"><input type="checkbox" '+(locks.has(k)?'checked':'')+' onchange="lock(\''+k+'\',this.checked)">保持原配置不变</label></div>';
}
function render(){
 const type=$('type').value,group=new Map();
 for(const a of car.options){
  const k=a.field,f=dict[k];
  if((scope!=='all'&&scope!==f.scope)||(type==='selected'?selected[k]==null:type!=='all'&&Number(f.visual)!=type))continue;
  if(!group.has(k))group.set(k,[]);group.get(k).push(a);
 }
 for(const el of $('scope').children){const on=scope===el.dataset.s;el.classList.toggle('on',on);el.setAttribute('aria-pressed',on)}
 const showAlt=$('showAlt').checked,alts=[...group.values()].filter(a=>a.length>1).length;
 $('altSwitch').hidden=!alts&&!showAlt;
 txt('num',group.size+' 项');
 const list=Array.from(group,([k,ls])=>({k,ls,a:ls.find(x=>x.value===choice[k])||ls[0]})).sort((a,b)=>b.a.delta-a.a.delta);
 const head='<div class="line title"><span></span><span>项目名称</span><span>原车配置</span><span></span><span>建议调整为</span><span>单项提升</span><button class="text" onclick="$(\'help\').showModal()">相对支持度 ⓘ</button></div>';
 const rows=list.map(({k,ls,a})=>{
  const f=dict[k],on=selected[k]===a.value,locked=locks.has(k),strength=support(a,'item'),expanded=openRow===k;
  const alt=ls.length>1;
  const target=alt&&showAlt?'<select aria-label="'+nameOf(k)+'备选值" '+(locked?'disabled':'')+' onchange="replaceValue(\''+k+'\',+this.value)">'+ls.map(o=>'<option value="'+o.value+'" '+(o.value===a.value?'selected':'')+'>'+val(k,o.value)+' · '+gain(o)+'</option>').join('')+'</select>':val(k,a.value);
  return '<div class="line item '+(on?'chosen':'')+'"><input type="checkbox" aria-label="选择'+nameOf(k)+'" '+(on?'checked ':'')+(locked?'disabled ':'')+'onchange="toggle(\''+k+'\','+a.value+',this.checked)">'+
    '<button class="name" aria-expanded="'+expanded+'" onclick="expand(\''+k+'\')">'+nameOf(k)+(expanded?' ﹀':' ›')+'<small>'+stage(k)+(locked?' · 已保留':alt?' · '+(ls.length-1)+' 个备选':'')+'</small></button>'+
    '<span class="before">'+val(k,a.old)+(a.imputed?'<small>待确认</small>':'')+'</span><span class="arrow">→</span><span class="target">'+target+(selected[k]!=null&&!on?'<small>组合已选 '+val(k,selected[k])+'</small>':'')+'</span><strong class="gain">'+gain(a)+'</strong><span class="tag '+strength+'">'+strength+'</span></div>'+(expanded?detail(k,a):'');
 }).join('');
 html('list',rows?head+rows:'<p class="empty">'+(car.base==null?'本版本暂时没有可比较的改进项目。':type==='selected'?'当前筛选范围内还没有已选项目。':'当前筛选范围内没有可选项目。')+'</p>');
}
function expand(k){openRow=openRow===k?'':k;render()}
function remember(){
 past.push({selected:{...selected},choice:{...choice},locks:[...locks],plan,active,max:$('max').value});
 if(past.length>40)past.shift();
}
function lock(k,on){remember();if(on){locks.add(k);delete selected[k]}else locks.delete(k);edit()}
function toggle(k,v,on){remember();if(on){selected[k]=v;choice[k]=v}else delete selected[k];edit()}
function replaceValue(k,v){remember();choice[k]=v;if(selected[k]!=null){selected[k]=v;edit()}else{render();panel()}}
function edit(){
 clearTimeout(schedule);const mark=++pending;plan=null;active='manual';
 if(car.base!=null&&Object.keys(selected).length)schedule=setTimeout(()=>{if(mark===pending)evaluate(false)},170);
 render();panel()
}
function preset(k,save=true){
 const next=car.plans[k];
 if(next&&Object.keys(next.changes).some(i=>locks.has(i))){note('这套方案包含你要保留的项目，请先取消保留或改选其他方案。');return}
 if(save)remember();
 if(['3','6','10'].includes(k))$('max').value=k;
 pending++;plan=next||null;active=k;selected=plan?{...plan.changes}:{};choice={...selected};render();panel();
}
function panel(){
 const n=Object.keys(selected).length;
 $('undo').disabled=!past.length;$('clear').disabled=!n;
 txt('qty',n+' 项');txt('explain',n?(active==='6'?'当前为均衡方案。兼顾评分提升和改动数量，最多调整 6 项。':active==='manual'?'已按你的选择搭配。增减项目后，整套方案自动更新。':'当前为'+titleFor(active)+'。可以换一套，也可以自己增减项目。'):'从可选项目中勾选，或选择一套推荐方案。');
 for(const el of $('limits').children){const on=el.dataset.k===active&&!!plan;el.classList.toggle('on',on);el.setAttribute('aria-pressed',on)}
 if(car.base==null)txt('explain','同价位参考不足，暂不提供方案。');
 html('score',car.base==null?'<b>暂无评分</b>':plan?'<div class="between"><div><b>方案优先级</b><span class="meter">'+plan.priority.toFixed(1)+'<small> / 100</small></span></div><div class="contrast">整车评分提升<strong>'+gain(plan)+'</strong></div></div><div class="barline"><div style="width:'+plan.priority+'%"></div></div><div class="between"><span>相对支持度 · '+support(plan,'plan')+'</span><span>整车评分 '+(car.base*100).toFixed(2)+' → '+(plan.after*100).toFixed(2)+'</span></div>':'<b>'+(n?'正在更新方案评分…':'选择项目后查看整套方案得分')+'</b>');
 txt('openPlan','已选 '+n+' 项'+(plan?'　·　'+plan.priority.toFixed(1)+' 分':'')+'　查看方案 ↓');
 txt('jumpPlan','已选 '+n+' 项　查看方案 ↓');dock();
 html('selected',Object.entries(selected).map(([k,v])=>'<div class="change"><div><b>'+nameOf(k)+'</b>'+(dict[k].scope==='year'?'<small>年款改进</small>':'')+'<div>'+val(k,old(k))+' → <strong>'+val(k,v)+'</strong></div></div><button aria-label="移除'+nameOf(k)+'" title="移除" onclick="toggle(\''+k+'\',0,false)">×</button></div>').join(''));
 html('locks',locks.size?[...locks].map(k=>'<button onclick="lock(\''+k+'\',false)">'+nameOf(k)+' ×</button>').join(''):'<span class="sub">点开项目名称，可指定哪些配置不变。</span>');
 $('calc').disabled=!n||car.base==null;$('auto').disabled=car.base==null;$('export').disabled=!plan;$('inspect').hidden=!plan;
 $('tools').hidden=car.base==null;$('limits').hidden=car.base==null;
 note([plan?.imputed?'请先确认部分原车配置。':'',plan?.above_cap?'已超过设置的提升上限。':'',plan?.delta<=0?'当前组合没有提升，建议更换项目。':'',plan&&support(plan,'plan')==='弱'?'这套方案的参考依据较少，建议先核实用户需求。':''].join(''));
}
function otherPlans(){
 let out='';
 for(const k of ['path','over']){
  const p=car.plans[k];if(!p)continue;
  const same=q=>q&&Object.keys(q.changes).length===Object.keys(p.changes).length&&Object.keys(q.changes).every(j=>q.changes[j]===p.changes[j]);
  if(['3','6','10'].some(key=>same(car.plans[key])))continue;
  out+='<section><div class="between"><strong>'+titleFor(k)+'</strong><b>'+p.priority.toFixed(1)+' 分</b></div><p class="sub">'+Object.entries(p.changes).map(([f,v])=>nameOf(f)+'　'+val(f,old(f))+' → '+val(f,v)).join('<br>')+'</p><button onclick="preset(\''+k+'\')">采用此方案</button></section>';
 }
 html('otherPlans',out);$('moreOptions').hidden=!out
}
function explainError(err){
 const msg=err.message||'';
 if(msg.includes('需先具备'))return msg.replace('需先具备','需要同时配备').replaceAll(' · ',' ');
 if(msg.includes('双色车身'))return '双色车身和异色车顶只能选择一项。';
 if(msg.includes('最大修改数'))return '已超过修改数量上限，请减少项目或调整方案条件。';
 if(msg.includes('上限内'))return '没有找到满足条件的方案，请放宽限制后重试。';
 if(msg.includes('最多搜索')||msg.includes('数量和增益上限')||msg.includes('参数范围')||msg.includes('检查修改'))return '请检查数量和提升上限。自动搭配最多选 10 项。';
 if(msg.includes('fetch')||msg.includes('文件'))return '暂时无法载入评分，请重新打开应用。';
 return '可比较的车型不足，暂时无法给这套组合评分。请尝试更换或移除部分项目。';
}
async function evaluate(auto){
 clearTimeout(schedule);const mark=++pending;
 try{
  note(auto?'正在搭配方案…':'正在更新评分…');
  const payload={version_id:car.id,changes:auto?{}:selected,frozen:[...new Set([...locks,...(auto?features.filter(f=>($('currentOnly').checked&&f.scope==='year')||($('functionalOnly').checked&&f.visual)).map(f=>f.id):[])])],limit:+$('max').value,cap:+$('cap').value/100,auto};
  const data=await NEVLocal.evaluate(car,veh,catalog,dict,payload);
  if(mark!==pending)return;

  if(auto){remember();active='auto';choice={...data.changes}}
  plan=data;selected={...plan.changes};render();panel();
 }catch(e){if(mark===pending){if(!plan)txt('score','当前方案暂未评分');note(explainError(e))}}
}
$('export').onclick=()=>{
 if(!plan||!car||$('app').hidden)return;
 const rows=[['车型',$('name').textContent],['方案',titleFor(active),'已选项目',Object.keys(selected).length],['优先级',plan.priority,'整车评分提升',gain(plan),'相对支持度',support(plan,'plan')],['原车评分',(car.base*100).toFixed(2),'调整后评分',(plan.after*100).toFixed(2)],['备注',$('hint').textContent],[],['已选项目','原车配置','调整为','适用范围'],...Object.entries(selected).map(([k,v])=>[plain(k),value(k,old(k)),value(k,v),stage(k)]),[],['可选项目','原车配置','可选调整','单项提升','相对支持度'],...car.options.map(o=>[plain(o.field),value(o.field,o.old),value(o.field,o.value),gain(o),support(o,'item')]),[],['评分用于同一车型比较，不能直接推算销量。']];
 const blob=new Blob(['\uFEFF'+rows.map(r=>r.map(x=>'"'+String(x).replaceAll('"','""')+'"').join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=$('name').textContent.replace(/[\\/:*?"<>|]/g,'-')+'_改进方案.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
$('guide').onclick=()=>$('help').showModal();
$('clear').onclick=()=>{remember();selected={};choice={};edit()};
$('undo').onclick=()=>{
 const prev=past.pop();if(!prev)return;
 pending++;selected=prev.selected;locks=new Set(prev.locks);choice=prev.choice;active=prev.active;plan=prev.plan;$('max').value=prev.max;
 if(!plan&&Object.keys(selected).length)edit();else{render();panel()}
};
$('adjust').onclick=()=>$('settings').showModal();
for(const btn of document.querySelectorAll('[data-close]'))btn.onclick=()=>btn.closest('dialog').close();
$('auto').onclick=()=>{
 for(const field of [$('max'),$('cap')])if(!field.value||!field.reportValidity()){field.focus();return}
 if(+$('max').value>10){$('max').setCustomValidity('自动搭配最多调整 10 项。');$('max').reportValidity();$('max').setCustomValidity('');return}
 $('settings').close();evaluate(true)
};
$('calc').onclick=()=>evaluate(false);
$('jumpPlan').onclick=$('openPlan').onclick=()=>$('cart').scrollIntoView({block:'start'});
$('showAlt').onchange=render;
$('type').onchange=render;
for(const el of $('scope').children)el.onclick=()=>{scope=el.dataset.s;render()};
for(const el of $('limits').children)el.onclick=()=>preset(el.dataset.k);
for(const id of ['brand','series','year'])$(id).onchange=()=>choose();
$('version').onchange=load;

$('prev').onclick=()=>picture(angle-1);$('next').onclick=()=>picture(angle+1);
let start=0;$('primary').onpointerdown=e=>{start=e.clientX;e.target.setPointerCapture(e.pointerId);e.preventDefault()};$('primary').onpointerup=e=>{if(Math.abs(e.clientX-start)>22)picture(angle+(e.clientX<start?1:-1));else if(Math.abs(e.clientX-start)<5)$('enlarge').click()};
choose(catalog.find(v=>v[0]===(new URLSearchParams(location.search).get('id')||'supplier:690575'))||catalog[0]);


function dock(){
 $('mobileDock').hidden=$('choices').getBoundingClientRect().top>=0||$('cart').getBoundingClientRect().top<=innerHeight;
}
addEventListener('scroll',dock,{passive:true});addEventListener('resize',dock);dock();
