import unittest
from katatank.duel_r75_guide_receipt import td_row
class Target(unittest.TestCase):
 def test_constant_full_win(self):
  self.assertTrue(all(abs(x-y)<1e-12 for x,y in zip(td_row([1,1],0,1),[1.,0.,0.]*3)))
 def test_pure_draw_terminal(self):
  self.assertEqual(td_row([],0,.5),[.5,.5,0.]*3)
 def test_later_learner_state_has_actual_terminal_mass(self):
  a=td_row([0.0],0,1.0)
  self.assertAlmostEqual(a[0],1-1/(1+361*.176));self.assertAlmostEqual(a[1],1/(1+361*.176))
  self.assertTrue(all(abs(sum(a[i:i+3])-1)<1e-12 for i in [0,3,6]))
