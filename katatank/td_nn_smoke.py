"""Real short-game TD integration, not full self-play training."""
import tempfile,unittest
from contextlib import contextmanager
import numpy as np
import torch
from katatank.td_targets import build_td,targets,td_loss,factors
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game,policy_value_smoke_loss
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class TDGradient(unittest.TestCase):
    def test_original_td_head_actual_search_gradient(self):
        torch.manual_seed(123);torch.set_num_threads(2)
        model=build_model("b2c16");e=NetworkEvaluator(model)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),2) as s:
                    yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,4,8)
            self.assertEqual(data["end_tick"],68)
            self.assertEqual(data["root_values"].shape,(17,2,2))
            target=targets(build_td(d),data,361)
            np.testing.assert_allclose(target.sum(2),1,atol=1e-6)
            for i in range(2):
                row=np.flatnonzero(data["seat"]==i)[-1]
                v=(data["root_values"][-1,i,0]+1)/2
                p=data["terminal_points"][i]/100
                for k,f in enumerate(factors(361)):self.assertAlmostEqual(target[row,k,0],f*v+(1-f)*p,places=6)
            model.train()
            loss=td_loss(model,data,target);self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in model.value_head.parameters()))
            print("ORIGINAL_TD_REAL_SEARCH_GRADIENT",len(data["seat"]),float(loss.detach()),flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
