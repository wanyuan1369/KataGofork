import copy,math,unittest
from katatank.duel_processed_review import reconstruct
class OriginalTarget(unittest.TestCase):
 def setUp(self):self.args=[[100,20],[100.,20.],[.5,-.3],[.6,.4],[True,True],12.]
 def test_source_fixture_keeps_raw(self):
  orig=copy.deepcopy(self.args);q,p=reconstruct(*self.args);self.assertEqual(q,[100,5]);self.assertEqual(self.args,orig);self.assertEqual(p,[100/105,5/105]);self.assertNotEqual(p,[100/120,20/120])
 def test_positive_cxx_round_not_bankers(self):
  self.assertEqual(reconstruct([4,1],[4.,1.],[0.,1.],[.5,.5],[True,True],1.)[0],[10,3])
 def test_int16_max_and_no_forged_edges(self):
  q,_=reconstruct([60000,30000,0],[60000.,30000.,0.],[0.,1.,0],[.6,.3,.1],[True]*3,1.)
  self.assertEqual(q,[30000,15000,0])
 def test_illegal_support_rejects(self):
  self.args[4][1]=False
  with self.assertRaises(ValueError):reconstruct(*self.args)
 def test_unvisited_backing_rejects(self):
  self.args[0][1]=0
  with self.assertRaises(ValueError):reconstruct(*self.args)
 def test_nonfinite_stats_reject(self):
  for ix in [1,2,3,5]:
   args=copy.deepcopy(self.args)
   if ix==5:args[ix]=float('nan')
   else:args[ix][0]=float('nan')
   with self.assertRaises(ValueError):reconstruct(*args)
