import unittest
from katatank.duel_ray_bound import certify,order
class Ray(unittest.TestCase):
 def test_two_states_same_mask(self):
  r=certify([[1.,0],[2.,0]],[[1,1],[1,1]],[0,1],[0,1]);self.assertEqual(r['maximum_strict_top1'],1)
 def test_overlapping_masks(self):
  r=certify([[1],[2]],[[1,1,0],[1,1,1]],[0,1],[0,1]);self.assertEqual(r['maximum_strict_top1'],1);self.assertEqual(r['independent_mask_upper_bound'],2)
 def test_disjoint(self):
  r=certify([[1],[2]],[[1,1,0],[0,1,1]],[0,2],[0,1]);self.assertEqual(r['maximum_strict_top1'],2)
 def test_cyclic(self):self.assertIsNone(order([1,2],[(1,2,3),(0,1,2)],4))
 def test_nonray(self):
  with self.assertRaises(ValueError):certify([[1,0],[0,1]],[[1,1],[1,1]],[0,1],[0,1])
 def test_sign(self):
  with self.assertRaises(ValueError):certify([[1],[-1]],[[1,1],[1,1]],[0,1],[0,1])
 def test_illegal(self):
  with self.assertRaises(ValueError):certify([[1]],[[1,0]],[1],[0])
if __name__=='__main__':unittest.main()
