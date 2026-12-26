"""Real disk/memory window equivalence and no repeated search verification."""
import copy,tempfile,unittest
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save
from katatank.training_window import GameSource,VerifiedWindow
from katatank.disk_window import DiskStore
from katatank.trainer_step import TrainerStep
from katatank.synchronous_training import run_cycles
from katatank.td_targets import build_td
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture

class DiskSmoke(unittest.TestCase):
    def test_disk_exact_training_and_tamper(self):
        torch.manual_seed(126);torch.set_num_threads(2)
        m=build_model("b2c16");e=NetworkEvaluator(copy.deepcopy(m))
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def factory():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            td=build_td(d);sources=[]
            store=DiskStore(Path(d)/"rows",td,trajectory_auxiliary=True)
            for n in (2,4,6):
                a=fixture(n);a.match.S.maxTick=8
                data=collect_search_game(a,e,factory,2,n)
                path=Path(d)/f"game-{n}.npz";save(path,data,a,e.fingerprint)
                source=GameSource(path,a,e,factory);sources.append(source);store.add(source)
            with self.assertRaisesRegex(ValueError,"duplicate game"):store.add(sources[0])
            mem=VerifiedWindow(sources,td,seed=19,min_rows=1,keep_rows=24,trajectory_auxiliary=True)
            with patch("katatank.disk_window.verify_game",side_effect=AssertionError("unexpected rerun")):
                disk=store.window(seed=19,min_rows=1,keep_rows=24)
                np.testing.assert_array_equal(mem._refs,disk._refs)
                t=TrainerStep(m,4,auxiliary=True,trajectory_auxiliary=True,optimistic=True)
                u=TrainerStep(copy.deepcopy(m),4,auxiliary=True,trajectory_auxiliary=True,optimistic=True)
                for _ in range(6):self.assertEqual(mem.train_next(t),disk.train_next(u))
                for p,q in zip(t.model.parameters(),u.model.parameters()):self.assertTrue(torch.equal(p,q))
                self.assertEqual(disk.cursor,24)
                store.window(seed=20,min_rows=1)
                with open(store._records[-1].path,"r+b") as f:
                    f.seek(-1,2);b=f.read(1);f.seek(-1,2);f.write(bytes([b[0]^1]))
                with self.assertRaisesRegex(ValueError,"cache changed"):store.window(seed=19,min_rows=1)
            print("DISK_WINDOW_EXACT_TRAINING",24,store.disk_bytes,flush=True)
    def test_disk_two_cycles(self):
        torch.manual_seed(7);torch.set_num_threads(2)
        t=TrainerStep(build_model("b2c16"),2)
        with tempfile.TemporaryDirectory() as d:
            def provider(cycle):
                a=fixture(2);a.match.S.maxTick=24
                yield a,f"map-{cycle}",101+cycle
            _,rows=run_cycles(t,"b2c16",Path(d)/"run",provider,cycles=2,playouts=2,depth=1,min_rows=1,max_samples=12,keep_rows=24,disk_window=True)
            self.assertEqual([r["window_rows"] for r in rows],[12,24])
            self.assertEqual([r["cumulative_samples"] for r in rows],[12,24])
            self.assertTrue(all(r["window_storage"]=="disk" for r in rows))
            self.assertEqual(rows[1]["producer_fingerprint"],rows[0]["next_producer_fingerprint"])
            print("DISK_TWO_GENERATIONS",24,flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
