"""Native pinned-source vs independent arithmetic and real weighted-stats fixtures."""
import ctypes as C,dataclasses,math,tempfile,unittest
from katatank import play_selection_lcb as l
from katatank.node_stats_bridge import build_node_stats,PlayerStats
def reference(z,stdev=5.,white=True):
 # Independently specified mathematical form, not the compiled implementation.
 q=z.edge_visits/max(z.visits,1);W=z.weight_sum*q;Q=z.weight_sq_sum*q*q;u=z.utility_mean;m2=z.utility_sq_mean
 if z.visits<=0 or W<=0 or Q<=0:return -2*stdev,2*stdev
 e=W*W/Q;prior=W/(e**3)
 m2=max(m2,u*u+1e-8)
 new_m2=m2+prior/(W+prior) # algebraically original weighted prior at radius 1
 e1=(W+prior)**2/(Q+prior**2)
 r=math.sqrt((new_m2-u*u)/e1)*stdev
 return (u if white else -u)-r,r
def ref_adjust(values,children,nonbest,cfg,white=True):
 pairs=[reference(x,cfg.stdevs,white) for x in children];v=list(values)
 ids=[i for i,w in enumerate(v) if w>0 and w>=cfg.min_visit_prop*nonbest]
 best=max(ids,key=lambda i:pairs[i][0]) if ids else None
 if cfg.enabled and best is not None and (cfg.use_non_buggy or best>0):
  for i,w in enumerate(values):
   if i==best:continue
   e=pairs[best][0]-pairs[i][0];r=pairs[i][1]
   if e<0:continue
   v[best]=max(v[best],((r+e)/(r+.20*e))**2*w)
 return v,pairs,best
class LCB(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();cls.dll=l.build(cls.tmp.name);cls.stats=build_node_stats(cls.tmp.name)
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def sample(self,mean,n=30,spread=.1,edge=None,seat=0):
  # Use the original compiled native accumulator with explicit unequal sample
  # weights and actual precomputed scalar win/loss utilities. No fabricated
  # visit moments and no game/training.
  with PlayerStats(self.stats,2) as s:
   for j in range(n):
    u=mean+(spread if j%2 else -spread);w=(1+j%4)/3
    s.append([[u,0.,0.,0.,0.,u],[-u,0.,0.,0.,0.,-u]],w)
   edge=n if edge is None else edge
   return l.ChildStats.from_snapshot(s.snapshot(seat,edge),edge)
 def apply(self,v,ch,nb,cfg=l.Config(enabled=True),**kw):
  return l.apply_lcb(self.dll,v,ch,nb,cfg,player_count=2,seat=0,stats_perspective='seat-self',**kw)
 def check(self,v,ch,nb,cfg):
  r=self.apply(v,ch,nb,cfg);rv,pairs,best=ref_adjust(v,ch,nb,cfg)
  for x,y in zip(r.weights,rv):self.assertAlmostEqual(x,y,places=10)
  for (x,y),a,b in zip(pairs,r.lcb,r.radii):self.assertAlmostEqual(x,a,places=10);self.assertAlmostEqual(y,b,places=10)
  self.assertEqual(r.best_eligible_index,best);return r
 def test_native_compiled_vs_math_weighted_and_promotion(self):
  a=self.sample(.7,80,.08,edge=40);b=self.sample(-.3,80,.15,edge=60);z=self.check([10.,40.],[a,b],40.,l.Config(enabled=True))
  self.assertEqual(z.best_eligible_index,0);self.assertGreater(z.weights[0],40.);self.assertEqual(z.weights[1],40.)
 def test_index_zero_bug_and_minimum_weight_gate(self):
  a=self.sample(.7,80,.05);b=self.sample(-.3,80,.2)
  r=self.check([10.,40.],[a,b],40.,l.Config(enabled=True,use_non_buggy=False));self.assertEqual(r.weights,(10.,40.))
  # pre-reduction best controls eligibility; weight 5 is below .15*40.
  r=self.check([5.,40.],[a,b],40.,l.Config(enabled=True));self.assertEqual(r.best_eligible_index,1);self.assertEqual(r.weights,(5.,40.))
 def test_zero_visits_and_flags(self):
  z=l.ChildStats(0,0,0.,0.,0.,0.,0.,0.);a=self.sample(.1)
  r=self.check([0.,3.],[z,a],3.,l.Config(enabled=True));self.assertEqual(r.lcb[0],-10.);self.assertEqual(r.radii[0],10.)
  r=self.apply([0.,3.],[z,a],3.,l.Config(enabled=False),always_compute=True);self.assertTrue(r.computed);self.assertEqual(r.weights,(0.,3.))
  r=self.apply([0.,3.],[z,a],3.,l.Config(enabled=True),never_use=True);self.assertFalse(r.computed);self.assertIsNone(r.lcb)
  r=self.apply([0.,3.],[z,a],3.);self.assertTrue(r.computed)
  r=self.apply([],[],-1e30,l.Config(enabled=True),always_compute=True);self.assertEqual(r.lcb,())
 def test_white_black_native_sign_and_self_seat(self):
  a=self.sample(.4,50);b=self.sample(-.1,40)
  ar=(l._Stats*2)(a.native(),b.native());D=C.c_double;v=(D*2)(10,20);o=(D*2)();lo=(D*2)();rad=(D*2)()
  for white in (1,0):
   self.assertEqual(self.dll.kt_lcb_apply(2,ar,v,20.,5.,.15,1,1,0,0,white,o,lo,rad),0)
   exp,pairs,_=ref_adjust([10.,20.],[a,b],20.,l.Config(enabled=True),bool(white))
   for x,y in zip(o,exp):self.assertAlmostEqual(x,y,places=10)
   for pair,x,y in zip(pairs,lo,rad):self.assertAlmostEqual(pair[0],x,places=10);self.assertAlmostEqual(pair[1],y,places=10)
  seat1=self.sample(.4,50,seat=1);r=l.apply_lcb(self.dll,[1.],[seat1],1.,l.Config(enabled=True),player_count=2,seat=1,stats_perspective='seat-self')
  self.assertAlmostEqual(r.lcb[0],reference(seat1,white=True)[0],places=10)
 def test_missing_or_wrong_edge_and_unsupported(self):
  with self.assertRaises(ValueError):l.ChildStats.from_snapshot({'visits':10},10)
  with PlayerStats(self.stats,2) as s:
   s.append([[.2,0,0,0,0,.2],[-.2,0,0,0,0,-.2]],2.)
   with self.assertRaises(ValueError):l.ChildStats.from_snapshot(s.snapshot(0,0),1)
  z=self.sample(.4)
  for bad in [dataclasses.replace(z,weight_sq_sum=0.),dataclasses.replace(z,utility_sq_mean=.01),dataclasses.replace(z,edge_visits=z.visits+1),dataclasses.replace(z,weight_sq_sum=.00001)]:
   with self.assertRaises(ValueError):self.apply([1.],[bad],1.)
  for cfg in [l.Config(enabled=True,dynamic_score_factor=.3),l.Config(enabled=True,ending_bonus_points=.5),l.Config(enabled=True,stdevs=0)]:
   with self.assertRaises(ValueError):self.apply([1.],[z],1.,cfg)
  with self.assertRaises(ValueError):l.apply_lcb(self.dll,[1.],[z],1.,player_count=4,seat=0,stats_perspective='seat-self')
  with self.assertRaises(ValueError):l.apply_lcb(self.dll,[1.],[z],1.,player_count=2,seat=0,stats_perspective='white')
