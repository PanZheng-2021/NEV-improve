import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from shared_sample_ps import split_series_ids, SharedSamplePSForest
from local_evidence_scoring import validate_explicit_partition


class SharedSampleTests(unittest.TestCase):
    def test_series_split_disjoint_complete_reproducible(self):
        ids=pd.Index([f'v{i}' for i in range(30)])
        series=pd.Series([f's{i//3}' for i in range(30)],index=ids)
        a,b=split_series_ids(series,20261105,0)
        self.assertFalse(set(series.loc[a])&set(series.loc[b]))
        self.assertEqual(set(a)|set(b),set(ids))
        self.assertEqual(len(set(series.loc[a])),5)
        self.assertEqual(list(a),list(split_series_ids(series,20261105,0)[0]))

    def test_global_route_preserves_alignment_and_price_validation(self):
        m=SharedSamplePSForest();b=pd.DataFrame({'x':[1,2]},index=['a','b'])
        np.testing.assert_array_equal(m.route(b,pd.Series([1.,100.],index=b.index)),[0,0])
        with self.assertRaises(ValueError):m.route(b,pd.Series([1.,100.],index=['b','a']))
        with self.assertRaises(ValueError):m.route(b,pd.Series([0.,100.],index=b.index))

    def test_explicit_partition_rejects_leakage_and_missing_rows(self):
        ids=pd.Index(['a','b','c']);s=pd.Series(['x','x','y'],index=ids)
        validate_explicit_partition(ids,['a','b'],['c'],s)
        with self.assertRaises(ValueError):validate_explicit_partition(ids,['a'],['b','c'],s)
        with self.assertRaises(ValueError):validate_explicit_partition(ids,['a','b'],['b','c'],s)
        with self.assertRaises(ValueError):validate_explicit_partition(ids,['a'],['c'],s)


if __name__=='__main__':unittest.main()
