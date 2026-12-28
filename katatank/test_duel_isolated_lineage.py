import unittest
from katatank.duel_isolated_lineage_receipt import match
class Trace(unittest.TestCase):
 def inputs(self):
  return dict(tick=4,seat=0,events=[],shots=0,hits=0,self_hits=0,requests=0,first_enemy=None,pre_enemy_certified=0,timeout_ticks=[],valid=True,score=0,decision_ms={'max':1.0}),[dict(tick=0,request=False,emitted=0,decision_ms=1.,legal_fire_ids=[])],[[0,[{},{}]]]
 def test_true_single_step(self):
  g,f,t=self.inputs();self.assertTrue(match(g,f,t)['valid'])
 def test_timeout_cannot_be_removed(self):
  g,f,t=self.inputs();f[0]['decision_ms']=101.
  with self.assertRaises(ValueError):match(g,f,t)
 def test_hidden_request(self):
  g,f,t=self.inputs();t[0][1][0]['fire']=True
  with self.assertRaises(ValueError):match(g,f,t)
 def test_invented_first_enemy(self):
  g,f,t=self.inputs();g['first_enemy']=2
  with self.assertRaises(ValueError):match(g,f,t)
 def test_missing_second_step(self):
  g,f,t=self.inputs();g['tick']=5
  with self.assertRaises(ValueError):match(g,f,t)
class Marginals(unittest.TestCase):
 def test_masked_probability_is_rejected(self):
  from katatank.duel_fresh_search_receipt import dist
  with self.assertRaises(ValueError):dist([.75,.25],[True,False])
 def test_missing_probability_mass_is_rejected(self):
  from katatank.duel_fresh_search_receipt import dist
  with self.assertRaises(ValueError):dist([.25,.25],[True,True])
 def test_only_legal_mass(self):
  from katatank.duel_fresh_search_receipt import dist
  dist([1,0],[True,False])
