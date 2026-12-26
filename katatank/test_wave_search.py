import tempfile,unittest,threading
import numpy as np
from katatank.wave_search import WaveSearch
from katatank.simultaneous_search import SimultaneousSearch
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute,Direct
from katatank.nn_features import encode,ACTION_COUNT,ACTIONS
from katatank.test_native_arena import fixture
class WaveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();d=cls.tmp.name
        cls.g=build_graph(d);cls.libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def ev(self,a):
        p=np.zeros((a.n,ACTION_COUNT))
        for i in range(a.n):
            if a.match.S.tanks[i].alive:
                legal=np.flatnonzero(encode(a,i)[2]);p[i,legal[:2]]=.5
        return [Direct(.5,.5,0,0,0,0,0,0) for _ in range(a.n)],p
    def test_single_worker_equivalence_and_wave_determinism(self):
        for n in (2,4,6):
            a=fixture(n)
            for _ in range(15):a.advance([{}]*n)
            before=a.native_state_bytes()
            outputs=[]
            for workers in (1,1,4,4):
                with GraphTable(self.g) as t,WaveSearch(t,*self.libs,self.ev,b"wave",3) as s:
                    c=s.run_parallel(a,17,workers)
                    self.assertEqual(s.completed,17);self.assertFalse(s.inflight)
                    reconstructed=np.zeros_like(c)
                    for joint,v in s.root_joint_visits.items():
                        for i,k in enumerate(joint):
                            if k>=0:reconstructed[i,k]+=v
                    np.testing.assert_array_equal(c,reconstructed)
                    np.testing.assert_array_equal(c.sum(1),[17]*n)
                    self.assertTrue(all(x["visits"]==18 for x in s.root.stats))
                    for joint,child in s.root.children.items():
                        b=a.clone();b.advance([dict(ACTIONS[k]) for k in joint])
                        self.assertEqual(b.native_state_bytes(),child.arena.native_state_bytes())
                    outputs.append((c.copy(),dict(s.root_joint_visits),s.root.stats))
            for x,y in ((outputs[0],outputs[1]),(outputs[2],outputs[3])):
                np.testing.assert_array_equal(x[0],y[0]);self.assertEqual(x[1:],y[1:])
            self.assertEqual(a.native_state_bytes(),before)
    def test_actual_overlap_and_reservation_cleanup_on_failure(self):
        a=fixture(2)
        for _ in range(15):a.advance([{}]*2)
        for fail in (False,True):
            barrier=threading.Barrier(2);threads=set();lock=threading.Lock()
            def ev(x):
                if x.tick>a.tick:
                    with lock:threads.add(threading.get_ident())
                    barrier.wait(timeout=10)
                    if fail:raise RuntimeError("injected worker failure")
                return self.ev(x)
            with GraphTable(self.g) as t,WaveSearch(t,*self.libs,ev,b"wave-overlap",1) as s:
                if fail:
                    with self.assertRaisesRegex(RuntimeError,"injected worker failure"):s.run_parallel(a,2,2)
                    self.assertEqual(s.completed,0);self.assertFalse(s.root_joint_visits)
                else:
                    c=s.run_parallel(a,2,2)
                    self.assertEqual(len(s.root_joint_visits),2)
                    self.assertEqual(s.completed,2)
                self.assertEqual(len(threads),2)
                self.assertFalse(s.inflight)
