import unittest
from katatank.duel_beam_transfer_review import eventcount,transfer
class Beam(unittest.TestCase):
 def base(self):return dict(events=[dict(owner=0,victim=1,projectile_id=10),dict(owner=0,victim=1,projectile_id=11)],hits=2,self_hits=0,enemy_self_hits=0,shots=2)
 def test_count(self):self.assertEqual(eventcount(self.base(),0),(2,0,0))
 def test_duplicate_projectile(self):
  b=self.base();b['events'][1]['projectile_id']=10
  with self.assertRaises(ValueError):eventcount(b,0)
 def test_other_self(self):
  b=self.base();b['events'][0]['owner']=1
  with self.assertRaises(ValueError):eventcount(b,0)
 def test_fabricated_higher_count(self):
  b=self.base();b['shots']=1
  with self.assertRaises(ValueError):eventcount(b,0)
 def test_heldout(self):self.assertEqual(transfer(dict(changed_argmax=0),set(range(4)),[True]*4)[0]['id'],'COURSE_TO_ACTION_MARGIN')
 def test_changed_not_accepted(self):self.assertEqual(transfer(dict(changed_argmax=4),set(range(4)),[True]*4)[0]['id'],'HOLDOUT_AND_ORDINARY_TRANSFER')
if __name__=='__main__':unittest.main()
