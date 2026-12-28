import unittest
from collections import Counter
from katatank.duel_counterfire_continuation import bucket,action_items,derive,PARENT
def ex(**kw):
 z=dict(original_action=dict(move=1,turn=1,fire=False),one_bit_counterfactual=dict(move=1,turn=1,fire=True),matched_motion=True,certified_before=False,actual_new_projectile_ids=[42],added_self_hit_events=[],added_enemy_hit_events=[],active_new_projectile_at_end=False,end_reason='tracked-projectile-resolved');z.update(kw);return z
class Conditional(unittest.TestCase):
 def test_motion(self):
  with self.assertRaisesRegex(ValueError,'steering'):bucket(ex(one_bit_counterfactual=dict(move=0,turn=1,fire=True)),0)
 def test_self_real(self):
  self.assertEqual(bucket(ex(added_self_hit_events=[dict(projectile_id=42,owner=0,victim=0)]),0),'self_hit')
 def test_wrong_owner(self):
  with self.assertRaisesRegex(ValueError,'attribution'):bucket(ex(added_self_hit_events=[dict(projectile_id=41,owner=1,victim=0)]),0)
 def test_actual_single_hit(self):
  self.assertEqual(bucket(ex(added_enemy_hit_events=[dict(projectile_id=42,owner=0,victim=1)]),0),'conditional_hit')
 def test_unresolved(self):
  self.assertEqual(bucket(ex(active_new_projectile_at_end=True,end_reason='counterfactual-terminal'),0),'unresolved')
 def test_earlytrunc_not_safe(self):
  with self.assertRaisesRegex(ValueError,'truncation'):bucket(ex(end_reason='maxsteps'),0)
 def test_one_bit(self):
  with self.assertRaisesRegex(ValueError,'steering'):bucket(ex(matched_motion=False),0)
 def test_unrelated_scope(self):
  with self.assertRaisesRegex(ValueError,'queue'):derive('.', 'wrong')
 def test_report_required(self):
  with self.assertRaises(FileNotFoundError):derive('/not-a-replay-filesystem-zi23',PARENT)
 def test_has_next_when_refuted(self):
  self.assertEqual([t['id'] for t in action_items(Counter(conditional_hit=2,self_hit=8,unresolved=14))],['PUBLIC_PROOF_GAP','PRESERVE_REJECTION','UNRESOLVED_IS_UNKNOWN'])
