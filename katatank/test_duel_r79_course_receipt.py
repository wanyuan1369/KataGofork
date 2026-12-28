import unittest
from katatank.duel_r79_course_receipt import exact_keys,require_complete
class FullCurriculum(unittest.TestCase):
 def test_balanced_keys(self):
  a=[dict(map='a',seat=s,mode=m) for s in (0,1) for m in ('control','guide')]
  exact_keys(a,{('a',s,m) for s in (0,1) for m in ('control','guide')})
 def test_win_only_cannot_omit_seat(self):
  a=[dict(map='a',seat=0,mode='guide')]
  with self.assertRaises(ValueError):exact_keys(a,{('a',s,m) for s in (0,1) for m in ('control','guide')})
 def test_duplicate_cannot_replace_loss(self):
  a=[dict(map='a',seat=0,mode='guide')]
  with self.assertRaises(ValueError):exact_keys(a+a,{('a',0,'guide'),('a',1,'guide')})
 def test_foreign_map(self):
  with self.assertRaises(ValueError):exact_keys([dict(map='b',seat=0,mode='guide')],{('a',0,'guide')})
 def test_terminal_both_win_and_loss_allowed(self):
  for v in ([100.,0.],[50.,50.],[0.,100.]):
   require_complete(dict(terminal=True,stop='terminal',td_rows=1,points=v),dict(td_rows=1,points=v),1)
 def test_capped_rows_not_trainable(self):
  with self.assertRaises(ValueError):require_complete(dict(terminal=False,stop='cap',td_rows=1,points=[100.,0.]),dict(td_rows=1,points=[100.,0.]),1)
