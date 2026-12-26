"""Actual Q data, verified window, original optional Q head, checkpoint."""
import tempfile,unittest
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from katatank.nn_model import build_model,Q_CONFIGS
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save,read
from katatank.training_window import GameSource,VerifiedWindow,verify_game
from katatank.td_targets import build_td,targets
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.nn_features import ACTION_COUNT
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class QSmoke(unittest.TestCase):
    def test_real_search_q_gradient_window_and_resume(self):
        import copy
        torch.manual_seed(182);torch.set_num_threads(2)
        name=Q_CONFIGS[0];model=build_model(name);e=NetworkEvaluator(copy.deepcopy(model))
        self.assertEqual(model.policy_head.num_policy_outputs,8)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,3,8)
            path=Path(d)/"game.npz";save(path,data,a,e.fingerprint)
            np.testing.assert_array_equal(read(path,a,e.fingerprint)["search_q_wl"],data["search_q_wl"])
            bad={**data,"search_q_wl":data["search_q_wl"].copy()}
            pos=tuple(np.argwhere(data["search_visits"]>0)[0]);old=bad["search_q_wl"][pos]
            bad["search_q_wl"][pos]=.123 if old!=.123 else -.456
            bp=Path(d)/"bad.npz";save(bp,bad,a,e.fingerprint)
            with self.assertRaisesRegex(ValueError,"deterministic search mismatch"):verify_game(GameSource(bp,a,e,search))
            td=build_td(d)
            model.train();model.zero_grad(set_to_none=True)
            parts=loss_parts(model,data,targets(td,data,361),np.array([0,1,30,31]))
            self.assertEqual(len(parts),4);self.assertTrue(torch.isfinite(parts[3]))
            parts[3].backward()
            for param in (model.policy_head.conv2p.weight,model.policy_head.linear_pass2.weight):
                grad=param.grad.reshape(8,ACTION_COUNT,-1)
                self.assertGreater(float(grad[6].abs().sum()),0.)
                self.assertEqual(float(grad[7].abs().sum()),0.)
                self.assertEqual(float(grad[:6].abs().sum()),0.)
            w=VerifiedWindow([GameSource(path,a,e,search)],td,seed=9,min_rows=1)
            t=TrainerStep(model,4)
            for _ in range(6):out=w.train_next(t)
            self.assertEqual(out["samples"],24)
            ck=Path(d)/"q.ckpt";save_checkpoint(t,ck,name,allow_v17=True)
            u=load_checkpoint(ck,expected_config=name,allow_v17=True)
            self.assertEqual(u.model.policy_head.num_policy_outputs,8)
            for p,q in zip(t.model.parameters(),u.model.parameters()):self.assertTrue(torch.equal(p,q))
            print("ACTUAL_Q_TRAINING",len(data["seat"]),int(data["search_visits"].sum()),out["samples"],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
