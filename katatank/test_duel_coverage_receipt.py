import unittest
from katatank.duel_coverage_receipt import effective,strict
class Covered(unittest.TestCase):
 def fixture(self):
  return dict(arm='stratified',steps=[dict(step=0,indices=list(range(8)),samples=8,fire=2)],initial_samples=0,fire_rows=[1,4],sample_counts={str(i):1 for i in range(8)},total_samples=8,fire_samples=2,resume=dict(raw_model=True,swa_model=True,optimizer=True,samples=8),after=dict(actions=[7]*8))
 def test_two_effective_actions(self):self.assertEqual(effective(self.fixture(),[7,22,7,7,22,7,7,7],{'steps':1,'batch':8})['fire_presentations'],2)
 def test_budget_mislabeled(self):
  with self.assertRaises(ValueError):effective(self.fixture(),[7,22,7,7,22,7,7,7],{'steps':2,'batch':8})
 def test_silent_presentation(self):
  x=self.fixture();x['steps'][0]['indices'][1]=0
  with self.assertRaises(ValueError):effective(x,[7,22,7,7,22,7,7,7],{'steps':1,'batch':8})
 def test_unknown_optimizer(self):
  x=self.fixture();x['resume']['optimizer']=False
  with self.assertRaises(ValueError):effective(x,[7,22,7,7,22,7,7,7],{'steps':1,'batch':8})
 def test_cold_deadline_not_valid(self):
  with self.assertRaises(ValueError):strict(dict(decision_ms={'max':677.9},timeout_ticks=[],valid=True))
 def test_conflicting_legal_ranking_winners(self):
  from katatank.duel_finite_ranking import finite
  gs=[dict(mask='c0',targets={'0':3}),dict(mask='e0',targets={'1':4})];r=finite(gs,3);self.assertEqual((r['settings_examined'],r['exact_correct']),(4,4));w=r['integer_witness'];self.assertGreater(w[1],w[0])
 def test_illegal_winner_in_ranking(self):
  from katatank.duel_finite_ranking import finite
  with self.assertRaises(ValueError):finite([dict(mask='80',targets={'1':3})],2)
 def test_invalid_raw_or_quantized_weights(self):
  from katatank.duel_forked_training_receipt import totals
  for bad in ([0,0],[-1,4]):
   with self.assertRaises(ValueError):totals(bad)
  self.assertEqual(totals([3,1]),(.75,.25))
