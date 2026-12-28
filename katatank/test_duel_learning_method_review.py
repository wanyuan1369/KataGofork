import copy,unittest
from katatank.duel_learning_method_review import root_check
def example():
 plan=dict(root_seeds=[1,7],prior_temp=1.1,mix=.25,concentration=10.83)
 seats=[]
 for s,seed in enumerate(plan['root_seeds']):
  a=[1.]+[0.]*36;z={k:list(a) for k in ('raw','post_temperature','alpha_fraction','root_policy','applied_policy','behavior_weights','behavior_prob')}
  z.update(seat=s,is_root=True,noise=True,seed=seed,call=0,noise_call=0,temperature=1.1,mix=.25,concentration=10.83,legal=[True]+[False]*36,behavior_u=.6,chosen=0,lcb={k:[] for k in ('lcb','indices','reduced','adjusted','radii')});seats.append(z)
 return dict(schema='katatank-integrated-selfplay-envelope-v1',source={'dirty':False},plan=plan,root_trace=[dict(tick=60,root_call=0,seats=seats)]),plan
class RootEvidence(unittest.TestCase):
 def test_matched(self):
  t,p=example();self.assertEqual(root_check(t,p),1)
 def test_root_rng_missing(self):
  t,p=example();t['root_trace'][0]['seats'][0]['noise_call']=5
  with self.assertRaises(ValueError):root_check(t,p)
 def test_mistaken_mask(self):
  t,p=example();t['root_trace'][0]['seats'][1]['legal'][0]=-1
  with self.assertRaises(ValueError):root_check(t,p)
 def test_invalid_prior(self):
  t,p=example();t['root_trace'][0]['seats'][1]['raw'][9]=.01
  with self.assertRaises(ValueError):root_check(t,p)
 def test_chosen_without_probability(self):
  t,p=example();t['root_trace'][0]['seats'][1]['chosen']=3
  with self.assertRaises(ValueError):root_check(t,p)
 def test_no_lcb(self):
  t,p=example();del t['root_trace'][0]['seats'][1]['lcb']['adjusted']
  with self.assertRaises(ValueError):root_check(t,p)
