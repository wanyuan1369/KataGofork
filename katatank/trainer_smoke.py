"""Short real-search data -> upstream optimizer smoke. Not a strength test."""
import tempfile,unittest
from contextlib import contextmanager
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.td_targets import build_td,targets
from katatank.trainer_step import TrainerStep
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class TrainerSmoke(unittest.TestCase):
    def test_original_optimizer_and_lookahead(self):
        torch.manual_seed(123);torch.set_num_threads(2)
        model=build_model("b2c16");e=NetworkEvaluator(model)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),2) as s:yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,4,8);td=targets(build_td(d),data,361)
            self.assertEqual(len(data["seat"]),34)
            trainer=TrainerStep(model,4)
            before={name:p.detach().clone() for name,p in model.named_parameters()}
            for step in range(6):
                result=trainer.step(data,td,np.arange(4)+4*step)
                self.assertEqual(result["samples"],4*(step+1))
                self.assertEqual(result["lookahead_counter"],(step+1)%6)
                self.assertTrue(np.isfinite(result["loss_sum"]))
            for group in trainer.optimizer.param_groups:
                scale=.5 if group["group_name"] in ("output","output_noreg") else 1.
                self.assertAlmostEqual(group["lr"],.00003/20*scale/.5)
            self.assertTrue(any(not torch.equal(p,before[name]) for name,p in model.named_parameters()))
            for p in model.parameters():self.assertTrue(torch.equal(p,trainer.env["lookahead_cache"][p]))
            print("UPSTREAM_OPTIMIZER_SMOKE",result,flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
