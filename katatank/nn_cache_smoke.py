import tempfile,unittest
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from katatank.nn_cache import build_cache,NativeNNCache,CachedNetworkEvaluator
from katatank.nn_model import build_model
from katatank.test_native_arena import fixture
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
class CacheSmoke(unittest.TestCase):
    def test_original_bucket_lru_and_threaded_hits(self):
        with tempfile.TemporaryDirectory() as d,NativeNNCache(build_cache(d),3,0) as c:
            for i in range(8):c.set(bytes([i]),[i])
            np.testing.assert_array_equal(c.get(b"\0",1),[0])
            c.set(b"\x08",[8]);self.assertIsNone(c.get(b"\x01",1))
            np.testing.assert_array_equal(c.get(b"\0",1),[0])
            with ThreadPoolExecutor(8) as pool:
                self.assertEqual(list(pool.map(lambda _:float(c.get(b"\0",1)[0]),range(128))),[0.]*128)
            c.clear();self.assertIsNone(c.get(b"\0",1))
    def test_real_network_cache_cross_search(self):
        torch.manual_seed(19);torch.set_num_threads(2)
        m=build_model("b2c16");a=fixture(2)
        with tempfile.TemporaryDirectory() as d,NativeNNCache(build_cache(d)) as c:
            e=CachedNetworkEvaluator(m,c);plain=NetworkEvaluator(m)
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            results=[]
            for ev in (plain,e,e):
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,ev,ev.fingerprint.encode(),2) as s:
                    counts=s.run(a,8)
                    results.append((counts.copy(),[dict(v) for v in s.root.stats],dict(s.root_joint_visits)))
            for x in results[1:]:
                np.testing.assert_array_equal(x[0],results[0][0]);self.assertEqual(x[1:],results[0][1:])
            self.assertGreater(e.misses,0);self.assertGreater(e.hits,0)
            with torch.no_grad():next(m.parameters()).add_(1.)
            with self.assertRaises(ValueError):e(a)
            print("ORIGINAL_NNCACHE_CROSS_SEARCH",e.hits,e.misses,flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
