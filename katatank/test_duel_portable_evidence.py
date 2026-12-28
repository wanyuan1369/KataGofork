import unittest
from collections import Counter
from katatank.duel_portable_evidence import scope_gate
class Portable(unittest.TestCase):
 def flags(self,normal,near):
  return scope_gate({'standard-development':Counter(normal),'synthetic-near':Counter(near)})
 def test_course_not_normal(self):
  s=self.flags(dict(loss=16),dict(win=2,windows=2,shots=2));self.assertEqual(s['standard_wins'],0);self.assertIn('NATIVE_WINS',s['next']);self.assertIn('DEPLOYED_GAME_FIRE',s['next'])
 def test_invalid_not_a_win(self):
  s=self.flags(dict(loss=15,invalid=1),dict(loss=2));self.assertIn('PERFORMANCE',s['next']);self.assertEqual(s['standard_wins'],0)
 def test_no_self_damage_alone_not_a_release(self):
  s=self.flags(dict(win=16,windows=16,shots=16),dict(loss=2));self.assertEqual(s['release'],'BLOCKED');self.assertEqual(s['formal_blind_games'],0)
 def test_own_damage_remains_open(self):
  self.assertIn('SELF_HIT',self.flags(dict(loss=16,self_hits=1),dict(loss=2))['next'])
