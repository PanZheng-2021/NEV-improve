import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from flexible_search import value_state,replacement_allowed,ranked_products,engineering_check,FlexibleRecommendationService
from check_constraints import VALUES
from unittest.mock import patch


class FlexibleTests(unittest.TestCase):
    def test_known_value_unknown_supply(self):
        self.assertEqual(value_state('U[铝合金]'),(1,None))
        self.assertEqual(value_state('U[265/45 R21]'),(1,None))
        self.assertEqual(value_state('未配置：测试占位'),(None,None))
        self.assertEqual(value_state('提供（供给状态未注明）'),(1,None))

    def test_replacement_not_ordinal_upgrade(self):
        with patch.dict(VALUES,{('v024','a'):'S[真皮]',('v024','b'):'U[织物]',('v024','c'):'不配备',('v024','u'):'未配置'}):
            self.assertTrue(replacement_allowed('v024','a','b'))
            self.assertFalse(replacement_allowed('v024','a','c'))
            self.assertTrue(replacement_allowed('v024','c','b'))
            self.assertFalse(replacement_allowed('v024','a','u'))

    def test_unknown_source_is_conditional(self):
        with patch.dict(VALUES,{('v024','u'):'未配置',('v024','b'):'U[织物]'}):
            result=engineering_check({'v024':'u'},{'v024':'b'},{})
            self.assertEqual(result['status'],'needs_review')
            self.assertTrue(any('原取值未知' in r['reason'] for r in result['needs_review']))

    def test_two_seat_constraint_remains(self):
        r=engineering_check({'v023':'C001'},{'v023':'C002'},{'ctx_seats':2})
        self.assertEqual(r['status'],'rejected')

    def test_pure_removal_is_not_a_replacement(self):
        self.assertFalse(replacement_allowed('v025','C007','C010'))
        self.assertFalse(replacement_allowed('v105','C003','C031'))
        self.assertTrue(replacement_allowed('v009','C006','C020'))
        self.assertTrue(replacement_allowed('v021','C002','C001'))

    def test_ranked_enumeration_covers_alternatives(self):
        self.assertEqual(set(ranked_products([[1,2],[3,4]],10)),{(1,3),(1,4),(2,3),(2,4)})

    def service(self):
        ids=pd.Index([f'i{i}' for i in range(16)])
        raw=pd.DataFrame({'v036':['C001']*4+['C002']*4+['C001']*4+['C002']*4},index=ids)
        labels=pd.Series([0]*4+[1]*4+[0]*4+[1]*4,index=ids)
        def leaf(start,score):return dict(leaf=1,info=dict(prods=list(ids[start:start+4]),label=score))
        trees={0:dict(leaf=0,feat='v036',value='C002',left=leaf(0,0),right=leaf(4,1)),
               10000:dict(leaf=0,feat='v036',value='C002',left=leaf(8,0),right=leaf(12,1))}
        m=SimpleNamespace(training_raw=raw,training_labels=labels,training_prices=pd.Series(100.,index=ids),
            training_series=pd.Series(['own']*8+['other']*8,index=ids),trees=trees,action_columns=['v036'],cap=SimpleNamespace(map_one=lambda f,v:v))
        ctx=pd.DataFrame({'ctx_vehicle_class':['A']*8+['B']*8,'ctx_seats':[5]*16},index=ids)
        return FlexibleRecommendationService(m,SimpleNamespace(tolerance=.2),ctx)

    def test_fixed_mixture_and_own_series_retained(self):
        service=self.service();state=service.prepare('i0',dict(ctx_guidance_price_cny=100,ctx_vehicle_class='A',ctx_seats=5,series_id='own'))
        self.assertEqual(state['peer_n'],15)
        self.assertEqual(state['same_series_n'],7)
        self.assertEqual(sum(state['route_weights']>0),2)
        weights=state['route_weights'].copy()
        old,_,_=service.score({'v036':'C001'},state);new,_,_=service.score({'v036':'C002'},state)
        self.assertGreater(new,old);self.assertLess(new,1.)
        np.testing.assert_array_equal(weights,state['route_weights'])

    def test_dependency_repair_explores_all_values(self):
        service=self.service();service.repair_truncated=False
        with patch('flexible_search.RULES',[{'type':'requires','if':'f','requires':'g'}]),patch.dict(VALUES,
            {('f','a'):'不配备',('f','b'):'标配',('g','a'):'不配备',('g','b'):'S[方案甲]',('g','c'):'S[方案乙]'}):
            got=list(service.repair({'f':'a','g':'a'},{'f':'b','g':'a'}, {'f':['a','b'],'g':['a','b','c']},{},10))
            self.assertEqual({r['g'] for r in got},{'b','c'})


if __name__=='__main__':unittest.main()
