import tempfile,unittest
import numpy as np
from katatank.simultaneous_search import SimultaneousSearch,search_decision,terminal_direct
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute,Direct
from katatank.nn_features import encode,ACTION_COUNT,ACTIONS
from katatank.test_native_arena import fixture

class SimultaneousTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();d=cls.tmp.name
        cls.g=build_graph(d);cls.stats=build_node_stats(d);cls.puct=build_puct(d)
        cls.fpu=build_fpu(d);cls.sel=build_selection(d);cls.back=build_recompute(d)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def make(self,t,e,depth=2):
        return SimultaneousSearch(t,self.stats,self.puct,self.fpu,self.sel,self.back,e,b"fixture",depth)
    def test_separate_seats_and_actual_native_children(self):
        for n in (2,4,6):
            a=fixture(n)
            for _ in range(15):a.advance([{}]*n)
            before=a.native_state_bytes()
            def evaluate(x):
                p=np.zeros((n,ACTION_COUNT))
                for i in range(n):
                    if x.match.S.tanks[i].alive:p[i,7+i]=.75;p[i,36]=.25
                return [Direct(.5,.5,0,0,0,0,0,0) for i in range(n)],p
            with GraphTable(self.g) as t,self.make(t,evaluate) as s:
                counts=s.run(a,12)
                np.testing.assert_array_equal(counts.sum(1),np.full(n,12))
                for i in range(n):
                    self.assertGreater(counts[i,7+i],0)
                    self.assertTrue((counts[i,np.arange(ACTION_COUNT)!=7+i].sum()==counts[i,36]))
                reconstructed=np.zeros_like(counts)
                for joint,k in s.root_joint_visits.items():
                    for i,action in enumerate(joint):reconstructed[i,action]+=k
                np.testing.assert_array_equal(counts,reconstructed)
                self.assertTrue(any(x.depth==2 for x in s.nodes.values()))
                for actions,child in s.root.children.items():
                    b=a.clone();b.advance([dict(ACTIONS[k]) if k>=0 else {} for k in actions])
                    self.assertEqual(b.native_state_bytes(),child.arena.native_state_bytes())
                self.assertEqual(a.native_state_bytes(),before)
    def test_terminal_labels_dead_seat_and_visit_sampling(self):
        a=fixture(4)
        for _ in range(15):a.advance([{}]*4)
        a.match.S.tanks[3].alive=0;a.match.S.maxTick=a.tick+4
        def evaluate(x):
            p=np.zeros((4,ACTION_COUNT))
            for i in range(3):p[i,7]=.5;p[i,36]=.5
            return [Direct(.5,.5,0,0,0,0,0,0) for i in range(4)],p
        with GraphTable(self.g) as t:
            with self.make(t,evaluate) as s:
                c=s.run(a,8);self.assertEqual(c[3].sum(),0)
                for child in s.root.children.values():
                    self.assertTrue(child.arena.terminal)
                    pts,_=child.arena.scores()
                    for i,d in enumerate(child.direct):self.assertAlmostEqual(d.whiteWinProb,pts[i]/100,places=6)
            joint,counts,chosen=search_decision(a,lambda:self.make(t,evaluate),8,np.random.default_rng(3))
            self.assertEqual(chosen[3],-1);self.assertEqual(joint[3],{})
            for i in range(3):self.assertGreater(counts[i,chosen[i]],0)
    def test_reject_illegal_prior(self):
        a=fixture(2)
        def bad(x):
            p=np.zeros((2,ACTION_COUNT));p[:,36]=1
            return [Direct(.5,.5,0,0,0,0,0,0)]*2,p
        with GraphTable(self.g) as t,self.make(t,bad) as s:
            with self.assertRaises(ValueError):s.run(a,2)
