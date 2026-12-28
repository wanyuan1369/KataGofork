import copy,unittest
from katatank.duel_generation_native_review import checkterm,issues
class Native(unittest.TestCase):
 def setUp(self):
  self.z=dict(invalid=None,map_sha256='g',setup_sha256='a',seat=0,seed=2,tick=81,scores=[0,100],terminal_state_sha256='t',outcome='loss',tape_file_sha256='p')
  self.r=dict(key=['g','a',2,0],tick=81,score=[0,100],terminal_sha256='t',real_outcome='loss',raw_tape_sha256='p')
 def test_good(self):self.assertEqual(checkterm([self.z],[self.r]),1)
 def test_missing(self):
  with self.assertRaises(ValueError):checkterm([self.z],[])
 def test_duplicate(self):
  with self.assertRaises(ValueError):checkterm([self.z],[self.r,self.r])
 def test_score(self):
  self.z.update(outcome='win');self.r.update(real_outcome='win')
  with self.assertRaises(ValueError):checkterm([self.z],[self.r])
 def test_swapped_roster(self):
  self.r['key'][3]=1
  with self.assertRaises(ValueError):checkterm([self.z],[self.r])
 def test_tape(self):
  self.r['raw_tape_sha256']='modified'
  with self.assertRaises(ValueError):checkterm([self.z],[self.r])
 def test_terminal(self):
  self.r['terminal_sha256']='changed'
  with self.assertRaises(ValueError):checkterm([self.z],[self.r])
 def test_invalid_never_passes(self):
  self.z['invalid']={'reason':'deadline'}
  with self.assertRaises(ValueError):checkterm([self.z],[self.r])
 def test_hard_windows(self):
  a=dict(all_invalid=[dict(hero_seat=0,seat=0,tick=60,reason='deadline',ms=600),dict(hero_seat=1,seat=1,tick=664,reason='deadline',ms=132)],guard_evidence={'eligible_decisions':1});x=dict(arms={'parent':a,'offspring':copy.deepcopy(a)},arms_compact={'parent':{'win':0},'offspring':{'win':0}},shared_valid=13)
  self.assertEqual({i['id'] for i in issues(x)},{'ORDINARY_GENERATION_TRANSFER','FIRST_COMBAT_DEADLINE','STEADY_COMBAT_DEADLINE','ORDINARY_WINDOW_CREATION'})
 def test_new_runs_not_auto_approved(self):
  x=dict(arms={k:dict(all_invalid=[],guard_evidence={'eligible_decisions':9}) for k in ('parent','offspring')},arms_compact={'parent':{'win':1},'offspring':{'win':10}},shared_valid=16);self.assertEqual([t['id'] for t in issues(x)],['INDEPENDENT_BLIND_REVIEW'])
if __name__=='__main__':unittest.main()
