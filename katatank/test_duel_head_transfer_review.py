import unittest
from katatank.duel_head_transfer_review import counts,fixed_gate
class HeadGates(unittest.TestCase):
 def test_nonfire_cannot_replace_a_fire(self):self.assertFalse(fixed_gate(dict(rows=6,correct=5,fire_rows=2,fire_correct=1)))
 def test_size_and_denominator(self):
  self.assertFalse(fixed_gate(dict(rows=5,correct=5,fire_rows=2,fire_correct=2)))
  self.assertFalse(fixed_gate(counts([28,30,25,33,15,13],[28,30,25,13,25,13])))
  self.assertTrue(fixed_gate(counts([28,30,25,33,15,13],[28,30,25,13,15,13])))
 def test_missing_or_illegal(self):
  with self.assertRaises(ValueError):counts([1,2],[1,2])
  with self.assertRaises(ValueError):counts([28,30],[28])
