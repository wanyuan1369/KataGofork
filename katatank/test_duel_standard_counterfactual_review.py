import copy,unittest
from katatank.duel_standard_counterfactual_review import validate_row
def example():
 return dict(root=dict(seat=1,tick=128,original_action=dict(move=0,turn=0,fire=False),fire_variant=dict(move=0,turn=0,fire=True),variant_certified=False,old_active_projectiles={'1':0}),intervention=True,same_motion=True,new_projectiles=[dict(owner=1,id=3,tick=128)],root_clock=[dict(tick=128,emitted=1)],counterfactual_end=dict(terminal=True,tick=133,projectiles={}),terminal_unknown=False,counterfactual_scores=[100.,0.],new_hit_events=[dict(owner=1,victim=0,projectile_id=3,tick=131)],new_self_events=[],new_active_at_end=[],classification='resolved-fixed-trace-hit-no-new-self')
class SingleBit(unittest.TestCase):
 def test_true_conditional_hit_not_a_win(self):self.assertEqual(validate_row(example()),('resolved-fixed-trace-hit-no-new-self','loss'))
 def test_altered_motion(self):
  v=example();v['root']['fire_variant']['turn']=1
  with self.assertRaises(ValueError):validate_row(v)
 def test_old_projectile(self):
  v=example();v['new_hit_events'][0]['projectile_id']=1
  with self.assertRaises(ValueError):validate_row(v)
 def test_live_terminal_is_unknown(self):
  v=example();v['counterfactual_end']['projectiles']={'3':1};v['new_active_at_end']=[3];v['new_hit_events']=[]
  with self.assertRaises(ValueError):validate_row(v)
  v['classification']='terminal-truncated-active';self.assertEqual(validate_row(v),('terminal-truncated-active','loss'))
 def test_omitted_birth(self):
  v=example();v['root_clock'][0]['emitted']=0
  with self.assertRaises(ValueError):validate_row(v)
 def test_wrong_victim(self):
  v=example();v['new_hit_events'][0]['victim']=1
  with self.assertRaises(ValueError):validate_row(v)
 def test_truncated_terminal(self):
  v=example();v['counterfactual_end']['terminal']=False
  with self.assertRaises(ValueError):validate_row(v)

from katatank.duel_reach_transfer_review import check_variant
def movement_variant():
 return dict(root_fire_action=22,request=1,emitted=1,root_clock=[{'emitted':1}],steps=[dict(action=22,events=[dict(owner=0,victim=1)])],own_hits=1,self_hits=0,terminal=False,terminal_unknown=True,scores=None)
class Motion(unittest.TestCase):
 def test_unfinished_stays_unknown(self):self.assertEqual(check_variant(movement_variant(),0,{'own_bullets':0}),'unknown')
 def test_scores_on_unfinished(self):
  v=movement_variant();v['scores']=[100,0]
  with self.assertRaises(ValueError):check_variant(v,0,{'own_bullets':0})
 def test_earlier_piece(self):
  with self.assertRaises(ValueError):check_variant(movement_variant(),0,{'own_bullets':1})
 def test_second_release(self):
  v=movement_variant();v['steps']+=v['steps'][:]
  with self.assertRaises(ValueError):check_variant(v,0,{'own_bullets':0})

from katatank.duel_bridge_receipt import samples
class ActualMinibatch(unittest.TestCase):
 def fixture(self):return dict(selected_rows=list(range(8)),initial_samples=0,final_samples=8,steps=[dict(row_indices=list(range(8)),samples=8,loss=1.,gradient_l2=1.)])
 def test_true_samples(self):self.assertEqual(samples(self.fixture(),[7]*7+[22]),dict(steps=1,presentations=8,different=8,fire_presentations=1))
 def test_cannot_claim_more_updates(self):
  v=self.fixture();v['final_samples']=24
  with self.assertRaises(ValueError):samples(v,[7]*8)
 def test_cannot_read_foreign_rows(self):
  v=self.fixture();v['steps'][0]['row_indices'][1]=99
  with self.assertRaises(ValueError):samples(v,[7]*8)
