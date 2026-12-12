"""Public contract and full offline data acceptance checks."""
import sys, unittest, json
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from api.server import app, d, m, car
from product import priority
from fastapi.testclient import TestClient
import engine as E
client=TestClient(app)
vid='supplier:690575'
def readjs(p):
    return json.loads(p.read_text(encoding='utf8').split('=',1)[1][:-1])
class Acceptance(unittest.TestCase):
    def test_balanced(self):
        from recommend import balanced_choice
        picks=[((1,),.08),((1,2),.09),((2,3),.092),((1,2,3),.10)]
        self.assertEqual(balanced_choice(picks),picks[2])
        self.assertEqual(balanced_choice([((1,),9),((1,2),10)])[0],(1,))
        for key in [vid, 'supplier:1078146']:
            expected=car(key)['plans']['6']
            response=client.post('/api/v2/evaluate',json=dict(version_id=key,auto=True,limit=6))
            self.assertEqual(response.status_code,200,response.text)
            for field in ['changes','delta','priority','relative_support']:
                self.assertEqual(response.json()[field],expected[field])
    def test_api(self):
        base='/api/v2/'
        for url in ['health','vehicles?brand=小米','vehicles/'+vid,'recommendations/'+vid,'plans/'+vid]:
            self.assertTrue(client.get(base+url).json())
        self.assertEqual(client.get(base+'vehicles/not-found').status_code,404)
        self.assertEqual(len(client.get(base+'vehicles').json()),5584)
        rec=car(vid)['plans']['3']
        def post(**kw):
            return client.post(base+'evaluate',json={'version_id':vid,**kw})
        for response in (post(changes=rec['changes']),post(auto=True,limit=3)):
            self.assertEqual(response.status_code,200,response.text)
            result=response.json()
            for k in ('priority','delta','changes','after','strength','rate','relative_support'):
                self.assertEqual(result[k],rec[k])
        manual=client.post(base+'evaluate',json={'version_id':'supplier:536772','changes':{'C63':3,'X049':1,'X092':1,'X114':1}})
        self.assertEqual(manual.json()['priority'],50.3)
        for extra in [dict(frozen=list(rec['changes'])),dict(limit=1)]:
            self.assertEqual(post(changes=rec['changes'],**extra).status_code,422)
        for bad in ({},{'no-such-field':2},{'C01':-1},{'C01':999}):
            self.assertEqual(post(changes=bad).status_code,422)
        for i in m['ids']:
            j=d.J['C01']
            if d.X[i,j]==3:
                self.assertTrue(E.check(d,i,{j:1}))
                break
        else:self.fail('keyless fixture')
    def test_display(self):
        import pandas as pd
        from relative_support import relative_grade
        links=readjs(ROOT.parent/'docs/links.js')
        self.assertEqual(set(links),set(d.idmap))
        for link in links.values():
            self.assertRegex(link,r'^https://www\.(autohome\.com\.cn/spec/\d+/|dongchedi\.com/auto/series/\d+/model-\d+)$')
        self.assertEqual(sum('autohome' in s for s in links.values()),5252)
        conf=readjs(ROOT.parent/'docs/support.js')
        self.assertEqual(conf,json.loads((ROOT/'configs/relative_support.json').read_text(encoding='utf8')))
        for key in ('item','plan'):
            table=pd.read_parquet(ROOT/'results'/('support_'+key+'.parquet'))
            self.assertEqual(table.relative_support.value_counts().to_dict(),conf[key+'_counts'])
            self.assertEqual(table.groupby('support_score').relative_support.nunique().max(),1)
        sample=client.get('/api/v2/recommendations/'+vid).json()['options']
        for opt in sample:
            self.assertEqual(opt['relative_support'],relative_grade(opt,conf['item']))
        y=readjs(ROOT.parent/'docs/local/outcomes.js')
        self.assertEqual(set(map(int,y)),set(m['ids']))
        for i in m['ids']:
            self.assertTrue(np.allclose(np.array(y[str(i)],dtype=float),np.r_[d.y[i],d.S[i]],atol=1e-9,rtol=0,equal_nan=True))
    def test_static_search(self):
        web=ROOT.parent/'docs'
        masks=readjs(web/'local/choices.js')
        self.assertEqual(len(masks),5512)
        for vid,mask in masks.items():
            self.assertEqual(len(mask),len(d.fs))
            self.assertIn(vid,d.idmap)
        photos=set()
        for part in (web/'originals').glob('*.js'):
            src=json.loads(part.read_text(encoding='utf8').split('window.NEVImages,')[1][:-2])
            for name,url in src.items():
                self.assertTrue(name.startswith(part.stem) and url.startswith('https://') and 'signature' not in url)
                photos.add(name)
        self.assertEqual(len(photos),54892)
        self.assertNotIn('/api/',(web/'app.js').read_text(encoding='utf8'))
        self.assertTrue((web/'search.js').exists())
    def test_offline(self):
        loc=ROOT.parent/'docs/data'
        photos={p.name for p in (ROOT.parent/'docs/cars').glob('*.webp')}
        fallback=(ROOT.parent/'docs/fallback.js').read_text(encoding='utf8')
        self.assertEqual(photos, set(json.loads(fallback.split('new Set(')[1].split(')')[0])))
        for mapping in (loc.parent/'originals').glob('*.js'):
            photos.update(json.loads(mapping.read_text(encoding='utf8').split('window.NEVImages,')[1][:-2]))
        cat=readjs(loc/'index.js')['catalog']
        self.assertEqual([a[0] for a in cat],list(d.z.index))
        checked=set();mids=m['ids'];counts=Counter()
        for p in loc.glob('s*.js'):
            for key,r in readjs(p).items():
                i=d.idmap[key]
                self.assertEqual('s'+str(d.g[i]),p.stem)
                self.assertEqual(key,r['id']);checked.add(key)
                self.assertEqual(r['values'],d.X[i].tolist())
                self.assertTrue(6<=len(r['images'])<=8)
                self.assertTrue(all(im[1] in photos for im in r['images']))
                self.assertTrue(r['palettes'])
                counts['palette_sets']+=len(r['palettes'])
                counts['multi_color']+=int(len(r['palettes'])>1)
                for color,angles in r['palettes'].items():
                    self.assertTrue(6<=len(angles)<=8)
                    self.assertEqual(len(angles),len(set(x[0] for x in angles)))
                    self.assertTrue(all(im[1] in photos for im in angles))
                self.assertTrue((loc.parent/'local'/('b'+str(d.g[i])+'.js')).exists())
                if r['base'] is None:
                    self.assertFalse(r['plans'] or r['options']);counts['no_score']+=1;continue
                peers=mids[(d.g[mids]!=d.g[i])&(d.p[mids]>=.8*d.p[i])&(d.p[mids]<=1.2*d.p[i])]
                self.assertEqual(len(peers),r['peers'])
                self.assertIn('6',r['plans'])
                self.assertNotIn('5',r['plans'])
                self.assertTrue(1<=len(r['plans']['6']['changes'])<=6)
                self.assertLessEqual(r['plans']['6']['relative'],.2000001)
                prev=1.
                for a in r['options']:
                    self.assertLessEqual(a['delta'],prev+1e-10)
                    prev=a['delta']
                    self.assertTrue(a['old']>=0 and a['target_n']>0 and a['target_series']>0)
                counts['items']+=len(r['options']);counts['plans']+=len(r['plans'])
                for a in [*r['options'],*r['plans'].values()]:
                    ch={d.J[k]:v for k,v in a['changes'].items()}
                    self.assertFalse(E.check(d,i,ch),key)
                    self.assertTrue(a['trees']>0 and a['delta']>0)
                    self.assertAlmostEqual(a['after'],r['base']+a['delta'],8)
                    self.assertEqual(priority(d,a),a['priority'])
                    for j,v in ch.items():
                        self.assertTrue(d.X[i,j]>=0 and d.X[i,j]!=v and m['ok'][j,v])
                        if j==d.J['X009'] and d.X[i,j] in (0,3,4):self.assertEqual(v,2)
                        if 'field' not in a:self.assertTrue((d.X[peers,j]==v).any(),(key,j,v))
        self.assertEqual(checked,set(d.idmap))
        print(len(photos),len(checked),counts)
if __name__=='__main__':unittest.main()
