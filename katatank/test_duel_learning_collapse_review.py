import unittest
from katatank.duel_learning_collapse_review import collapse
a=[0,0,0,0,0,3,0,0];b=[0,1,0,0,0,3,0,0]
class CollapseControls(unittest.TestCase):
 def test_recovery_not_sustained(self):
  self.assertEqual(collapse([(0,b),(1,a),(2,b),(3,a),(4,a)]),dict(first=1,sustained_through_final=3))
  self.assertEqual(collapse([(0,a),(1,b)]),dict(first=0,sustained_through_final=None))
 def test_all_zero_not_a_single_active_channel(self):
  self.assertEqual(collapse([(0,[0]*8)]),dict(first=None,sustained_through_final=None))
 def test_bad_count(self):
  with self.assertRaises(ValueError):collapse([(0,b),(0,a)])
  with self.assertRaises(ValueError):collapse([(0,[1]*7)])
