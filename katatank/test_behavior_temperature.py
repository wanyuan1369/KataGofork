import unittest,tempfile,ctypes as C,random,math,copy
from katatank.behavior_temperature import choose_temperature,sample_behavior,go_temperature,prepare_legal_weights,root_prior_temperature,provenance_record
from katatank.behavior_temperature_oracle import build
class Temperature(unittest.TestCase):
 def test_native_scalar_parity(self):
    # Exact source blocks compiled; known variate replaces only Rand draw.
    with tempfile.TemporaryDirectory() as tmp:
      lib=build(tmp);rng=random.Random(671932)
      vectors=[[-4,0,1,1,3,9],[0,1,1,0],[1e-300,1e-250,0,1e-302],[1,1,1,1],[100,2,7,-1,0],[2,0,0],[-1,4,4,0],[.0002,.001,1.9,3.1]]
      for _ in range(150):
        q=[rng.choice([-1.,0.,rng.random()*100]) for i in range(17)];q[0]=rng.random()+1e-8;vectors.append(q)
      ncase=0
      for v in vectors:
        n=len(v);raw=(C.c_double*n)(*v)
        for temp in (0.,1e-6,1e-4,.000101,.15,.75,1.,1.5,5.):
         for below in (0.,.01,.2,1.):
          for u in (0.,rng.random(),math.nextafter(1.,0.)):
            out=(C.c_double*n)();draw=C.c_int(-1)
            k=lib.kt_behavior_temperature(raw,n,temp,below,u,out,C.byref(draw))
            py=choose_temperature(v,temperature=temp,only_below_prob=below,known_random_variate=u)
            self.assertEqual(k,py.chosen_index,(v,temp,below,u))
            self.assertEqual(draw.value,int(py.rng_consumed))
            for a,b in zip(out,py.processed_relative_weights):self.assertTrue(math.isclose(a,b,rel_tol=1e-13,abs_tol=1e-14))
            self.assertAlmostEqual(sum(py.normalized_probabilities),1.,places=13)
            self.assertTrue(all(prob==0 for q,prob in zip(v,py.normalized_probabilities) if q<=0))
            ncase+=1
      self.assertGreater(ncase,10000)
 def test_mask_and_explicit_prior_fallback(self):
    raw=[9,7,0,-1,0];mask=[False,True,True,True,True];priors=[.4,-1,0,.2,.3]
    p,s=sample_behavior(raw,mask,temperature=1.,only_below_prob=1.,known_random_variate=.375,prior_with_negative_sentinels=priors,allow_legal_prior_fallback=True)
    self.assertEqual(p.masked_positive_indices,(0,1))
    self.assertEqual(p.weights,(0.,0.,0.,.2,.3))
    self.assertEqual(p.fallback,'legal_prior_after_zero_weight')
    self.assertEqual(s.chosen_index,3)
    self.assertEqual(s.normalized_probabilities[:3],(0.,0.,0.))
    p,s=sample_behavior(raw,mask,temperature=1.,only_below_prob=1.,known_random_variate=.375,prior_with_negative_sentinels=priors)
    self.assertEqual(p.fallback,'no_selectable_weight');self.assertIsNone(s.chosen_index)
    p,s=sample_behavior([0]*3,[True]*3,temperature=1.,only_below_prob=1.,known_random_variate=.2,prior_with_negative_sentinels=[0,-1,0],allow_legal_prior_fallback=True)
    self.assertIsNone(s.chosen_index);self.assertEqual(s.normalized_probabilities,(0.,0.,0.))
    # A zero legal prior must not mask positive already-visited mass.
    p,s=sample_behavior([2,0],[True,True],temperature=0.,only_below_prob=1.,prior_with_negative_sentinels=[0,1])
    self.assertEqual(s.chosen_index,0)
    p=prepare_legal_weights([0,0,0],[True,True,True],candidate_mask=[False,True,False],prior_with_negative_sentinels=[.5,.25,.25],allow_legal_prior_fallback=True)
    self.assertEqual(p.weights,(0.,.25,0.))
 def test_signed_sentinel_cannot_pose_as_mask(self):
    with self.assertRaises(ValueError):prepare_legal_weights([9,3],[-1,0])
    with self.assertRaises(ValueError):prepare_legal_weights([9,3],[True,True],candidate_mask=[-1,1])
    with self.assertRaises(ValueError):root_prior_temperature([.4,.6],[-1,0],temperature=1.)
 def test_temp_zero_threshold_and_tie(self):
    z=choose_temperature([5,5,0],temperature=0,only_below_prob=1,known_random_variate=.99)
    self.assertEqual(z.chosen_index,0);self.assertFalse(z.rng_consumed)
    z=choose_temperature([8,2,0],temperature=0,only_below_prob=.1,known_random_variate=.95)
    self.assertEqual(z.chosen_index,1);self.assertTrue(z.rng_consumed)
    self.assertIsNone(choose_temperature([2,1],temperature=.75,only_below_prob=1).chosen_index)
    with self.assertRaises(ValueError):choose_temperature([1,2],temperature=.75,only_below_prob=1,known_random_variate=1)
 def test_go_schedule_explicit(self):
    for t,exp in ((0,.75),(19,.45),(38,.3)):
        self.assertAlmostEqual(go_temperature(halflife=19,early=.75,late=.15,current_turn=t,board_x=19,board_y=19),exp)
    self.assertAlmostEqual(go_temperature(halflife=19,early=.75,late=.15,current_turn=9,board_x=9,board_y=9),.45)
    with self.assertRaises(TypeError):go_temperature(halflife=19,early=.75,late=.15,current_turn=19)
 def test_root_prior_temperature_distinct(self):
    # Zero remains legal-zero; negative retains sentinel, masked tensor
    # positive prior becomes negative rather than stealing probability mass.
    q=root_prior_temperature([.8,.2,0,-2,.9],[True,True,True,False,False],temperature=.5)
    self.assertAlmostEqual(q[0],16/17,places=6);self.assertAlmostEqual(q[1],1/17,places=6)
    self.assertEqual(q[2:],(0.,-2.,-1.))
    self.assertIsNone(root_prior_temperature([0,-1],[True,False],temperature=1.1))
 def test_provenance_unchanged(self):
    raw=[3,9,2,0];target=[8,2,4,0];q=[.25,-.5,.1,0];old=copy.deepcopy((raw,target,q));records=[]
    for t in (0,.15,.75,1.):
        p,s=sample_behavior(raw,[True,True,True,False],temperature=t,only_below_prob=1,known_random_variate=.2)
        records.append(provenance_record(prepared=p,sample=s,behavior_action=2,policy_target=target,root_q=q,sampling_weight_source='fixture visits; not upstream final behavior weights',behavior_source='actual stored own action; historical RNG unknown'))
    self.assertEqual((raw,target,q),old)
    for r in records:self.assertEqual((r['real_behavior_action'],r['policy_target'],r['root_q']),(2,tuple(target),tuple(q)))
if __name__=='__main__':unittest.main()
