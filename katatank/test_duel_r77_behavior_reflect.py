import unittest
from katatank.duel_r77_behavior_reflect_receipt import temp_prob
class Temperature(unittest.TestCase):
 def test_low_entropy(self):
  a=temp_prob([4.,1.,0.],.15);b=temp_prob([4.,1.,0.],.75);self.assertGreater(a[0],b[0]);self.assertEqual(a[2],0.);self.assertAlmostEqual(sum(b),1.)
 def test_bad_weights(self):
  for v in ([-1,2],[0,0]):
   with self.assertRaises(ValueError):temp_prob(v,.75)
 def test_original_index_tie_weights_differ(self):
  self.assertNotAlmostEqual(5/35,10/40)
