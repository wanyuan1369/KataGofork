"""Actual network searches, persistent replay and tamper tests."""
import tempfile,unittest
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save,read,validate
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class SearchDataSmoke(unittest.TestCase):
    def test_real_search_persistence_and_replay(self):
        torch.manual_seed(123);torch.set_num_threads(2)
        e=NetworkEvaluator(build_model("b2c16"))
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),2) as s:yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,4,8)
            path=Path(d)/"game.npz"
            save(path,data,a,e.fingerprint)
            got=read(path,a,e.fingerprint)
            for k,v in data.items():np.testing.assert_array_equal(v,got[k])
            with self.assertRaises(FileExistsError):save(path,data,a,e.fingerprint)
            for key in ("spatial","search_visits","root_joint_counts","terminal_points","chosen"):
                bad={**data,key:data[key].copy()};bad[key].flat[0]+=1
                with self.assertRaises(ValueError):validate(bad,a,e.fingerprint)
            with self.assertRaises(ValueError):read(path,a,"0"*64)
            print("REPLAY_VERIFIED_SEARCH_DATA",len(data["seat"]),int(data["search_visits"].sum()),flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
