"""Actual V17 short search -> original policy/value/TD -> SGD/Lookahead.
No full training, GPU kernel, or deployment claim.
"""
import tempfile,unittest
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.td_targets import build_td,targets
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class V17TrainerSmoke(unittest.TestCase):
    def test_original_v17_adaptive_sgd(self):
        torch.manual_seed(919);torch.set_num_threads(2)
        name="b7c96h3tfrs-fson-silu";m=build_model(name);e=NetworkEvaluator(m)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            a=fixture(2);a.match.S.maxTick=8
            data=collect_search_game(a,e,search,2,8);td=targets(build_td(d),data,361)
            t=TrainerStep(m,2)
            before={k:p.detach().clone() for k,p in m.named_parameters()}
            for step in range(6):
                out=t.step(data,td,np.array([step%2*2,step%2*2+1]))
                self.assertTrue(np.isfinite(out["loss_sum"]))
                self.assertEqual(out["samples"],2*(step+1))
                self.assertEqual(out["lookahead_counter"],(step+1)%6)
            self.assertTrue(any(not torch.equal(p,before[k]) for k,p in m.named_parameters() if k.startswith("blocks.")))
            self.assertEqual(t.running["weights"]["norm_normal_batch"],6)
            self.assertEqual(t.running["weights"]["norm_input_batch"],6)
            for p in m.parameters():self.assertTrue(torch.equal(p,t.env["lookahead_cache"][p]))
            with self.assertRaisesRegex(ValueError,"V17 checkpoint"):save_checkpoint(t,Path(d)/"blocked.ckpt",name)
            print("V17_ACTUAL_SEARCH_SGD",out,flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
