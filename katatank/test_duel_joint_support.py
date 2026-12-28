import unittest
from katatank.duel_joint_support import realize
class Joint(unittest.TestCase):
 def test_diagonal_normalization(self):
  z=realize([(0,0),(1,1)],[1,1],[3,3]);self.assertTrue(z['feasible']);self.assertEqual(z['witness'],[[0,0,3],[1,1,3]])
 def test_individually_seen_but_not_jointly(self):
  z=realize([(0,0),(1,1)],[1,0],[0,1]);self.assertFalse(z['feasible']);self.assertEqual(z['unassigned'],1)
 def test_flow_can_reverse_a_previous_assignment(self):
  z=realize([(0,0),(0,1),(1,0)],[1,1],[1,1]);self.assertTrue(z['feasible']);self.assertEqual(z['witness'],[[0,1,1],[1,0,1]])
 def test_zero_mass(self):
  with self.assertRaises(ValueError):realize([(0,0)],[0],[1])
 def test_bad_edge(self):
  with self.assertRaises(ValueError):realize([(0,1)],[1],[1])
