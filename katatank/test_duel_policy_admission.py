import unittest
from katatank.duel_policy_admission import check_profile,check_visits
class PolicyScope(unittest.TestCase):
 def test_deny_missing_source(self):
  with self.assertRaisesRegex(ValueError,'unbound'):check_profile({},'v3')
 def test_deny_cross_profile(self):
  with self.assertRaisesRegex(ValueError,'re-search'):check_profile(dict(commit='a'*40,dirty=False,fire_profile='v1'),'v3')
 def test_deny_dirty(self):
  with self.assertRaisesRegex(ValueError,'unbound'):check_profile(dict(commit='a'*40,dirty=True,fire_profile='v3'),'v3')
 def test_unrenormalized(self):
  a=[True]*37;v=[0]*37;v[7]=12;b=a[:];b[7]=False
  with self.assertRaisesRegex(ValueError,'deployment-illegal'):check_visits(a,b,v,12)
  self.assertEqual(v[7],12)
 def test_unvisited_illegal_set_changed(self):
  a=[True]*37;v=[0]*37;v[7]=12;b=a[:];b[8]=False
  with self.assertRaisesRegex(ValueError,'legal set differs'):check_visits(a,b,v,12)
 def test_budget_and_compatible(self):
  v=[0]*37;v[7]=12;b=[True]*37
  with self.assertRaisesRegex(ValueError,'budget'):check_visits(b,b,v,11)
  check_profile(dict(commit='b'*40,dirty=False,fire_profile='v3'),'v3');check_visits(b,b,v,12)
