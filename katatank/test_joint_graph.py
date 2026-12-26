import tempfile
import random
import unittest
from katatank.edge_bridge import build_edge,catch_up
from katatank.graph_bridge import build_graph,GraphTable
from katatank.joint_graph import JointGraph
from katatank.test_native_arena import fixture

class JointGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.edge=build_edge(cls.tmp.name)
        cls.graph=build_graph(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_original_catch_up_cases(self):
        rng=random.Random(20261226)
        for _ in range(2000):
            child=rng.randrange(1000);edge=rng.randrange(1000)
            leak=rng.choice((0.,.01,.5,1.));draw=rng.choice((False,True))
            expected=edge<child and not(leak>0 and draw)
            self.assertEqual(catch_up(self.edge,child,edge,leak,draw),(expected,edge+int(expected)))
        self.assertEqual(catch_up(self.edge,10,10,0,False),(False,10))
        with self.assertRaises(ValueError):catch_up(self.edge,1,-1,0,False)
    def test_joint_transition_against_direct_referee(self):
        for n in (2,4,6):
            a=fixture(n)
            with GraphTable(self.graph) as table:
                g=JointGraph(table,self.edge)
                rng=random.Random(n)
                for k in range(25):
                    actions=[dict(move=rng.uniform(-1,1),turn=rng.uniform(-1,1),fire=bool(i%2)) for i in range(n)]
                    before=a.native_state_bytes()
                    b,e=g.transition(a,b"test-history:"+str(k).encode(),actions,b"test-history:"+str(k+1).encode())
                    c=a.clone();c.advance(actions)
                    self.assertEqual(b.native_state_bytes(),c.native_state_bytes())
                    self.assertEqual(a.native_state_bytes(),before)
                    b2,e2=g.transition(a,b"test-history:"+str(k).encode(),actions,b"test-history:"+str(k+1).encode())
                    self.assertEqual(e,e2)
                    self.assertEqual(b.native_state_bytes(),b2.native_state_bytes())
                    self.assertTrue(g.catch_up_edge(e,2,0,False))
                    self.assertTrue(g.catch_up_edge(e,2,0,False))
                    self.assertFalse(g.catch_up_edge(e,2,0,False))
                    a=b
                    if a.terminal:break
    def test_invalid_joint_actions_do_not_mutate(self):
        a=fixture(2);before=a.native_state_bytes()
        with GraphTable(self.graph) as table:
            g=JointGraph(table,self.edge)
            with self.assertRaises(ValueError):g.transition(a,b"a",[{}],b"b")
            with self.assertRaises(ValueError):g.transition(a,b"a",[{},dict(move=float("nan"))],b"b")
            self.assertEqual(a.native_state_bytes(),before)
            self.assertEqual(g.edges,{})
