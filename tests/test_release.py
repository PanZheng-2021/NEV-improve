"""Release-level tests: independent loading, exact fixture and fresh training."""
from pathlib import Path
import sys,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import pipeline


class ReleaseTests(unittest.TestCase):
    def test_input_snapshot_and_manifest(self):
        self.assertEqual(pipeline.verify_manifest(),True)
        inputs=pipeline.load_training_inputs()
        self.assertEqual(len(inputs['raw']),4751)
        self.assertEqual(len(inputs['raw'].columns),105)
        self.assertEqual(len(inputs['sentiments'].columns),16)

    def test_model_load_and_current_case(self):
        r=pipeline.recommend('ah:7649:2026:92aadf7994b950bc',bootstrap_n=0)
        self.assertEqual(r['positive_fields'],6)
        self.assertEqual(r['positive_value_options'],9)
        self.assertAlmostEqual(r['score_before'],0.5581005492782409,places=12)

    def test_training_has_no_deployed_model_dependency(self):
        from unittest.mock import patch
        with patch.object(pipeline,'load_bundle',side_effect=AssertionError('training must not load deployed pickle')):
            model=pipeline.train_model(n_estimators=1,progress=None)
        self.assertEqual(len(model.trees),1)
        self.assertEqual(model.weights,[0,0,0,40,100,20,100])
        self.assertFalse(set(model.structure_fit_ids[0])&set(model.estimation_ids[0]))


if __name__=='__main__':unittest.main()
