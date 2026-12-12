'use strict';
// Only the selected photo requests an external original. A preview is never labelled as an original.
window.NEVImages=Object.create(null);
const NEVPhotos=(()=>{
 const parts=new Map(),cache=new Map();
 function index(file){
  const prefix=file.slice(0,2);
  if(!parts.has(prefix)){
   parts.set(prefix,new Promise(resolve=>{
    const el=document.createElement('script');
    el.src='originals/'+prefix+'.js';
    el.onload=()=>{el.remove();resolve(true)};
    el.onerror=()=>{el.remove();parts.delete(prefix);resolve(false)};
    document.head.append(el);
   }));
  }
  return parts.get(prefix);
 }
 function preload(url,remote){
  return new Promise(resolve=>{
   const im=new Image();im.referrerPolicy='no-referrer';im.decoding='async';
   let done=false;
   const finish=ok=>{if(done)return;done=true;clearTimeout(timer);im.onload=im.onerror=null;resolve(ok?im:null)};
   const timer=setTimeout(()=>finish(false),remote?12000:5000);
   im.onerror=()=>finish(false);
   im.onload=()=>finish(im.naturalWidth>=(remote?500:1)&&im.naturalHeight>=(remote?250:1));
   im.src=url;
  });
 }
 function original(file){
  if(!cache.has(file)){
   const promise=index(file).then(ok=>ok&&NEVImages[file]?preload(NEVImages[file],true):null);
   cache.set(file,promise);
   if(cache.size>4)cache.delete(cache.keys().next().value);
   promise.then(img=>{if(!img&&cache.get(file)===promise)cache.delete(file)});
  }
  return cache.get(file);
 }
 const local=file=>!window.NEVFallback||NEVFallback.has(file);
 function show(img,file,alt,fit){
  const retry=img.parentElement.querySelector('.retryPhoto');
  retry.hidden=true;retry.onclick=()=>show(img,file,alt,fit);
  const stamp=Symbol();img.ticket=stamp;img.alt=alt;img.style.visibility='hidden';
  img.removeAttribute('src');img.dataset.file=file;img.dataset.quality='loading';
  img.referrerPolicy='no-referrer';
  let ready=false;
  function paint(pic,quality){
   if(img.ticket!==stamp||ready)return;
   if(!pic)return;
   ready=quality==='original';img.dataset.quality=quality;
   img.src=pic.src;if(img.complete)fit(img);
   retry.hidden=true;
  }
  const preview=local(file)?preload('cars/'+file,false):Promise.resolve(null);
  preview.then(pic=>{if(pic)paint(pic,'preview')});
  original(file).then(async pic=>{
   if(img.ticket!==stamp)return;
   if(pic)paint(pic,'original');
   else if(!(await preview)&&img.ticket===stamp){
    img.dataset.quality='unavailable';retry.hidden=false;
   }
  });
 }
 return {show,local};
})();
