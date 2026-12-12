// From repo root: node model/tests/balanced.cjs [stride] [offset]
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
global.window=global;
function load(name){vm.runInThisContext(fs.readFileSync(path.resolve(__dirname,'../../docs',name+'.js'),'utf8'))}
for(const file of ['search','score','local/model','local/choices','data/index'])load(file);
const dict=Object.fromEntries(NEV.features.map((f,j)=>[f.id,{...f,j}]));
const stride=Number(process.argv[2]||1),offset=Number(process.argv[3]||0);
let ok=0,skip=0,fail=0;
for(let i=offset;i<570;i+=stride){
 load('data/s'+i);load('local/b'+i);
 for(const [id,car] of Object.entries(CARS)){
  if(car.base==null){assert(!car.plans['6']);skip++;continue}
  const p=car.plans['6'];
  try{
   const session=NEVLocal.setup(NEVForest,car,NEV.catalog,dict,NEVDraws[id]);
   const result=session.score({auto:true,limit:6,frozen:[],cap:.2,changes:{}});
   assert.deepEqual(result.changes,p.changes);
   for(const k of ['after','priority','trees','ess','rate','q10']){
    assert(Math.abs(result[k]-p[k])<1e-8,id+' '+k+' '+result[k]+' vs '+p[k]);
   }
   // Exercise the live search as well as the published default.
   if(ok===0){
    const locked=Object.keys(p.changes)[0];
    const custom=session.score({auto:true,limit:6,frozen:[locked],cap:.21,changes:{}});
    assert(!Object.hasOwn(custom.changes,locked));
    assert(Object.keys(custom.changes).length<=6 && custom.delta>0 && custom.relative<=.210000001);
   }
   ok++;
  }catch(error){if(fail++<8)console.log(id,error.message)}
 }
 if((i-offset)%(stride*30)===0)console.log(i,ok,skip,fail)
}
console.log(JSON.stringify({ok,skip,fail}));
if(fail)process.exitCode=1;
