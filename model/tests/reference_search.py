"""Offline fixtures for the native browser search. Run from the application directory."""
import sys,random,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from product import load_all,configure,Session
d,m=load_all()
rng=random.Random(2407)
vids=['supplier:'+str(x) for x in (690575,536772,1002838,1078119,1087639,1087640)]
vids+=rng.sample(list(d.z.index),90)
fixtures=[]
for ix,vid in enumerate(vids):
 sess=Session(d,m,d.idmap[vid])
 if not sess.ready:continue
 top=[d.fs[j]['id'] for j,v in sess.pos[:3]]
 for limit,cap,fr in [(3,.2,[]),(5,.2,[f['id'] for f in d.fs if f['visual'] or f['scope']=='year']),(10,.2,[]),(rng.randint(1,9),rng.choice([.025,.08,.14,.33]),top),(4,.001,top[:1])]:
  req=dict(limit=limit,cap=cap,frozen=fr,changes={},auto=True)
  try:out=configure(sess,**req)
  except ValueError as e:out={'error':str(e)}
  fixtures.append([vid,req,out])
print('cases',len(fixtures),flush=True)
Path('logs/reference_search.json').write_text(json.dumps(fixtures,ensure_ascii=False),encoding='utf8')
