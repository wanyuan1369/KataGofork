"""Real search -> verified training window -> two original auxiliary losses."""
import copy,tempfile,unittest
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from katatank.nn_model import build_model,Q_CONFIGS
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save
from katatank.training_window import GameSource,VerifiedWindow
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.nn_features import ACTION_COUNT
from katatank.td_targets import build_td,targets
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class AuxiliarySmoke(unittest.TestCase):
    def test_actual_auxiliary_training_and_resume(self):
        torch.manual_seed(97);torch.set_num_threads(2)
        name=Q_CONFIGS[0];m=build_model(name);e=NetworkEvaluator(copy.deepcopy(m))
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,3,8);path=Path(d)/"game.npz";save(path,data,a,e.fingerprint)
            td=build_td(d);labels=targets(td,data,361);rows=np.array([0,1,30,31])
            m.train();m.zero_grad(set_to_none=True)
            parts=loss_parts(m,data,labels,rows,auxiliary=True)
            self.assertEqual(len(parts),6);self.assertTrue(all(torch.isfinite(x) for x in parts))
            parts[4].backward(retain_graph=True)
            for param in (m.policy_head.conv2p.weight,m.policy_head.linear_pass2.weight):
                grad=param.grad.reshape(8,ACTION_COUNT,-1)
                self.assertGreater(float(grad[2].abs().sum()),0.)
                self.assertEqual(float(grad[:2].abs().sum()+grad[3:].abs().sum()),0.)
            m.zero_grad(set_to_none=True);parts[5].backward()
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0 for p in m.value_head.parameters()))
            self.assertTrue(all(p.grad is None for p in m.policy_head.parameters()))
            t=TrainerStep(m,4,auxiliary=True);w=VerifiedWindow([GameSource(path,a,e,search)],td,seed=9,min_rows=1)
            for _ in range(6):out=w.train_next(t)
            ck=Path(d)/"aux.ckpt";save_checkpoint(t,ck,name,allow_v17=True)
            u=load_checkpoint(ck,expected_config=name,allow_v17=True)
            self.assertTrue(u.auxiliary)
            for _ in range(6):
                self.assertEqual(t.step(data,labels,rows),u.step(data,labels,rows))
            for p,q in zip(t.model.parameters(),u.model.parameters()):self.assertTrue(torch.equal(p,q))
            print("REAL_AUXILIARY_TRAINING",out["samples"],u.state["global_step_samples"],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
