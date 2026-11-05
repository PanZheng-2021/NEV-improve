import unittest
from unittest.mock import patch
from upgrade_search import upgrade_allowed, reachable_leaves, relative_gain


class UpgradeTests(unittest.TestCase):
    def test_feature_loss_and_supply_downgrade(self):
        values = {('v063','a'):'S[主驾驶位+无照明,副驾驶位+无照明]',
                  ('v063','b'):'S[主驾驶位+无照明]',
                  ('v063','c'):'S[主驾驶位+无照明]O[副驾驶位+无照明]',
                  ('v063','d'):'S[主驾驶位+无照明,副驾驶位+无照明,后排]'}
        with patch('upgrade_search.VALUES',values):
            self.assertFalse(upgrade_allowed('v063','a','b'))
            self.assertFalse(upgrade_allowed('v063','a','c'))
            self.assertTrue(upgrade_allowed('v063','a','d'))

    def test_unknown_source_cannot_become_claimed_upgrade(self):
        with patch('upgrade_search.VALUES',{('v001','a'):'不配备',('v001','b'):'标配'}):
            self.assertTrue(upgrade_allowed('v001','a','b'))
            self.assertFalse(upgrade_allowed('v001','a','b',True))
            self.assertTrue(upgrade_allowed('v001','a','a',True))

    def test_sibling_keeps_prefix_when_bad_child_is_pruned(self):
        leaf=lambda name:dict(leaf=1,name=name)
        tree=dict(leaf=0,feat='a',value='upgrade',left=leaf('original'),
                  right=dict(leaf=0,feat='b',value='downgrade',right=leaf('bad'),
                             left=dict(leaf=0,feat='c',value='upgrade',right=leaf('good'),left=leaf('partial'))))
        stats=dict(pruned_branches=0,reachable_leaves=0)
        got=list(reachable_leaves(tree,{'a':['old','upgrade'],'b':['old'],'c':['old','upgrade']},lambda f,v:v,stats))
        paths={node['name']:path for node,path in got}
        self.assertNotIn('bad',paths)
        self.assertEqual(paths['good'],(('a','==','upgrade'),('b','!=','downgrade'),('c','==','upgrade')))
        self.assertIn('partial',paths)
        self.assertIn('original',paths)
        self.assertEqual(stats['pruned_branches'],1)

    def test_repeated_field_intersects_prefix(self):
        leaf=lambda name:dict(leaf=1,name=name)
        tree=dict(leaf=0,feat='a',value='x',left=leaf('other'),right=dict(leaf=0,feat='a',value='y',right=leaf('impossible'),left=leaf('ok')))
        stats=dict(pruned_branches=0,reachable_leaves=0)
        got=list(reachable_leaves(tree,{'a':['x','y']},lambda f,v:v,stats))
        self.assertNotIn('impossible',[node['name'] for node,_ in got])

    def test_relative_not_percentage_points(self):
        self.assertAlmostEqual(relative_gain(.6,.72),.2)
        self.assertIsNone(relative_gain(0.,.3))

    def test_service_keeps_upgrade_prefix_and_rescores_alternative_leaf(self):
        from types import SimpleNamespace
        import numpy as np
        import pandas as pd
        from context_tree import ContextPSTree
        from price_aware_model import PriceRecommendationService, PriceReference
        ids=pd.Index([f'case{i}' for i in range(120)])
        a,b,c='v036','v073','v023'
        raw=pd.DataFrame({a:['C001']*30+['C002']*90,
                          b:['C002']*30+['C001']*30+['C002']*60,
                          c:['C001']*60+['C002']*30+['C001']*30},index=ids)
        labels=pd.Series([1]*6+[0]*24+[1]*27+[0]*3+[1]*18+[0]*12+[1]*9+[0]*21,index=ids)
        prices=pd.Series(100000.,index=ids);groups=pd.Series(ids,index=ids)
        def leaf(i):
            group=ids[i*30:(i+1)*30]
            return dict(leaf=1,info=dict(label=float(labels.loc[group].mean()),prods=list(group),n=30))
        tree=dict(leaf=0,feat=a,value='C002',left=leaf(0),right=dict(leaf=0,feat=b,value='C001',right=leaf(1),
                 left=dict(leaf=0,feat=c,value='C002',right=leaf(2),left=leaf(3))))
        model=SimpleNamespace(action_columns=[a,b,c],training_prices=prices,training_series=groups,
            training_raw=raw,training_labels=labels,training_price_imputed=pd.Series(False,index=ids),
            training_sales_imputed=pd.Series(False,index=ids),trees={0:tree},route=lambda b,p:np.array([0]),
            walk=ContextPSTree.walk,cap=SimpleNamespace(transform=lambda x:x,map_one=lambda f,v:v))
        ref=PriceReference().fit(prices,labels*100,groups)
        svc=PriceRecommendationService(model,ref)
        original=pd.Series({a:'C001',b:'C002',c:'C001','UPC':'new'},name='new')
        bg=pd.DataFrame(index=['new']);context=dict(ctx_guidance_price_cny=100000,series_id='new',sales_score=1,ctx_seats=5)
        best=svc.recommend(original,bg,context,min_relative_gain=.2,max_relative_gain=None)
        self.assertEqual(best['proposals'][0]['changes'],{a:'C002',c:'C002'})
        self.assertEqual(best['proposals'][0]['local_score_after'],.6)
        self.assertAlmostEqual(best['proposals'][0]['relative_score_gain'],2.)
        self.assertGreater(best['branch_search']['pruned_branches'],0)
        self.assertEqual(svc.recommend(original,bg,context)['proposals'],[])
        capped=svc.recommend(original,bg,context,max_relative_gain=.5)
        self.assertEqual(capped['proposals'][0]['changes'],{a:'C002'})
        self.assertAlmostEqual(capped['proposals'][0]['local_score_after'],.3)
        high_context=dict(context,sales_score=1000)
        high=svc.recommend(original,bg,high_context,max_relative_gain=None)
        self.assertEqual(high['reference']['sales_high'],1)
        self.assertTrue(high['proposals'])
        self.assertEqual(svc.recommend(original,bg,context,min_changes=5,max_relative_gain=None)['proposals'],[])


if __name__=='__main__':unittest.main()
