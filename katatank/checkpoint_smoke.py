"""Real search data, save at sync, reload, verify uninterrupted SGD continuation."""
import tempfile,unittest
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.td_targets import build_td,targets
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class CheckpointSmoke(unittest.TestCase):
    def test_real_data_resume_matches_uninterrupted(self):
        torch.manual_seed(123);torch.set_num_threads(2)
        model=build_model("b2c16");e=NetworkEvaluator(model)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),2) as s:yield s
            a=fixture(2);a.match.S.maxTick=68
            data=collect_search_game(a,e,search,4,8);td=targets(build_td(d),data,361)
            t=TrainerStep(model,4);path=Path(d)/"checkpoint.ckpt"
            t.step(data,td,np.arange(4))
            with self.assertRaises(ValueError):save_checkpoint(t,path,"b2c16")
            for j in range(1,6):t.step(data,td,np.arange(4)+4*j)
            save_checkpoint(t,path,"b2c16")
            self.assertFalse(Path(str(path)+".tmp").exists())
            with self.assertRaises(ValueError):load_checkpoint(path,expected_batch=8)
            u=load_checkpoint(path,expected_config="b2c16",expected_batch=4)
            self.assertEqual(u.state["global_step_samples"],24)
            for j in range(6):
                rows=np.arange(4)+j*4
                x=t.step(data,td,rows);y=u.step(data,td,rows)
                self.assertEqual(x,y)
            for (name,p),(name2,q) in zip(t.model.named_parameters(),u.model.named_parameters()):
                self.assertEqual(name,name2);self.assertTrue(torch.equal(p,q),name)
                self.assertEqual(set(t.optimizer.state[p]),set(u.optimizer.state[q]))
                for k in t.optimizer.state[p]:self.assertTrue(torch.equal(t.optimizer.state[p][k],u.optimizer.state[q][k]))
            self.assertEqual(t.state["global_step_samples"],48)
            print("REAL_CHECKPOINT_RESUME_MATCH",48,flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
