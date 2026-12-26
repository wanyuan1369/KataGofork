"""Verified search games -> original shuffle -> original training step."""
import tempfile,unittest
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save
from katatank.training_window import GameSource,VerifiedWindow,verify_game
from katatank.trainer_step import TrainerStep
from katatank.td_targets import build_td
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.test_native_arena import fixture
class WindowSmoke(unittest.TestCase):
    def test_verified_multiple_games_training(self):
        torch.manual_seed(321);torch.set_num_threads(2)
        model=build_model("b2c16");e=NetworkEvaluator(model)
        with tempfile.TemporaryDirectory() as d:
            g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
            @contextmanager
            def search():
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
            sources=[]
            for n in (2,4):
                a=fixture(n);a.match.S.maxTick=8
                data=collect_search_game(a,e,search,3,n)
                p=Path(d)/f"game{n}.npz";save(p,data,a,e.fingerprint)
                sources.append(GameSource(p,a,e,search))
            # In-range forged root values survive ordinary native replay but
            # must fail the actual search rerun.
            bad={**data,"root_values":data["root_values"].copy()}
            bad["root_values"][0,0,0]=.123 if data["root_values"][0,0,0]!=.123 else .456
            bp=Path(d)/"bad.npz";save(bp,bad,a,e.fingerprint)
            with self.assertRaisesRegex(ValueError,"deterministic search mismatch"):verify_game(GameSource(bp,a,e,search))
            td=build_td(d)
            w=VerifiedWindow(sources,td,seed=9,min_rows=1,keep_rows=12)
            self.assertEqual((w.desired,w.used,w.kept),(12,12,12))
            self.assertEqual(len(set(map(tuple,w._refs.tolist()))),12)
            trainer=TrainerStep(model,4)
            for _ in range(3):out=w.train_next(trainer)
            self.assertEqual(out["samples"],12)
            self.assertTrue(np.isfinite(out["loss_sum"]))
            with self.assertRaises(StopIteration):w.train_next(trainer)
            print("VERIFIED_SHUFFLED_TRAINING",w.used,w.cursor,out["samples"],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
