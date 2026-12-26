"""Actual search, all adapted objective branches, optimizer and restored profile."""
import copy,tempfile,unittest
from contextlib import contextmanager
from pathlib import Path
import torch
from katatank.nn_model import build_model,Q_CONFIGS
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save
from katatank.training_window import GameSource,VerifiedWindow
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.td_targets import build_td
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class OptimisticSmoke(unittest.TestCase):
    def test_all_adapted_objectives_actual_training(self):
        torch.manual_seed(372);torch.set_num_threads(2)
        name=Q_CONFIGS[0];m=build_model(name);e=NetworkEvaluator(copy.deepcopy(m))
        with self.assertRaises(ValueError):TrainerStep(m,4,optimistic=True)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,3,8);path=Path(d)/"game.npz";save(path,data,a,e.fingerprint)
            w=VerifiedWindow([GameSource(path,a,e,search)],build_td(d),seed=9,min_rows=1,trajectory_auxiliary=True)
            t=TrainerStep(m,4,auxiliary=True,trajectory_auxiliary=True,optimistic=True)
            before=m.policy_head.linear_pass2.weight.detach().clone()
            for _ in range(6):out=w.train_next(t)
            grad=m.policy_head.linear_pass2.weight.grad.reshape(8,-1)
            for k in range(7):self.assertGreater(float(grad[k].abs().sum()),0.,k)
            self.assertEqual(float(grad[7].abs().sum()),0.)
            delta=(m.policy_head.linear_pass2.weight.detach()-before).reshape(8,-1)
            for k in (4,5):self.assertGreater(float(delta[k].abs().sum()),0.)
            ck=Path(d)/"all.ckpt";save_checkpoint(t,ck,name,allow_v17=True)
            u=load_checkpoint(ck,expected_config=name,allow_v17=True)
            self.assertTrue(u.optimistic and u.auxiliary and u.trajectory_auxiliary)
            self.assertEqual(u.state["global_step_samples"],24)
            for x,y in zip(m.parameters(),u.model.parameters()):self.assertTrue(torch.equal(x,y))
            print("ALL_ADAPTED_OBJECTIVES_TRAINING",out["samples"],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
