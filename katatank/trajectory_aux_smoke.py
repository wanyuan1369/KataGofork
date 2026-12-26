"""Actual 2/4/6 search labels, verified shuffled batches and original four losses."""
import copy,tempfile,unittest
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save
from katatank.training_window import GameSource,VerifiedWindow
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.trajectory_targets import derive
from katatank.td_targets import build_td
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class TrajectoryAuxSmoke(unittest.TestCase):
    def test_actual_multiplayer_trajectory_training(self):
        torch.manual_seed(592);torch.set_num_threads(2)
        m=build_model("b2c16");e=NetworkEvaluator(copy.deepcopy(m))
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            sources=[]
            for n in (2,4,6):
                a=fixture(n);a.match.S.maxTick=8
                data=collect_search_game(a,e,search,3,8+n)
                labels=derive(data,a)
                np.testing.assert_allclose(labels["opponent_policy"].sum(1),1,atol=1e-6)
                self.assertTrue(np.all(labels["variance_time"]>=0))
                self.assertTrue(np.any(labels["future_position"]!=0))
                p=Path(d)/f"game{n}.npz";save(p,data,a,e.fingerprint);sources.append(GameSource(p,a,e,search))
            t=TrainerStep(m,4,auxiliary=True,trajectory_auxiliary=True)
            w=VerifiedWindow(sources,build_td(d),seed=9,min_rows=1,trajectory_auxiliary=True)
            for _ in range(6):out=w.train_next(t)
            self.assertEqual(out["samples"],24)
            grad=m.policy_head.linear_pass2.weight.grad.reshape(6,-1)
            self.assertGreater(float(grad[1].abs().sum()),0.)
            self.assertGreater(float(grad[3].abs().sum()),0.)
            self.assertTrue(all(p.grad is not None for p in m.value_head.conv_futurepos.parameters()))
            ck=Path(d)/"trajectory.ckpt";save_checkpoint(t,ck,"b2c16")
            u=load_checkpoint(ck);self.assertTrue(u.trajectory_auxiliary and u.auxiliary)
            for p,q in zip(m.parameters(),u.model.parameters()):self.assertTrue(torch.equal(p,q))
            print("REAL_TRAJECTORY_AUX_TRAINING",out["samples"],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
