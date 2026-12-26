"""Short real referee games, optimizer continuation, wave batches and local selection."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.gatekeeper import verify_pairs
from katatank.nn_model import build_model,Q_CONFIGS
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.synchronous_training import parser,validate_launch,run_cycles
from katatank.td_targets import build_td,targets
from katatank.test_native_arena import fixture
from katatank.graph_bridge import GraphTable,build_graph
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.trainer_step import TrainerStep
from contextlib import contextmanager

class FeedbackSmoke(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(403)

    def test_optimizer_resume(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d=Path(tmp.name)
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        e=NetworkEvaluator(build_model("b2c16"))
        @contextmanager
        def factory():
            with GraphTable(g) as table,SimultaneousSearch(table,*libs,e,e.fingerprint.encode(),1) as search:
                yield search
        a=fixture(2);a.match.S.maxTick=68
        game=collect_search_game(a,e,factory,2,8)
        td=targets(build_td(d),game,361)
        for opt,name in (("AdamW","b2c16"),("Muon",Q_CONFIGS[0])):
            t=TrainerStep(build_model(name),4,optimizer_name=opt,swa_period=24)
            before=t.model.conv_spatial.weight.detach().clone()
            for i in range(6):t.step(game,td,np.arange(4)+4*i)
            self.assertFalse(torch.equal(before,t.model.conv_spatial.weight))
            path=d/(opt+".ckpt")
            save_checkpoint(t,path,name,allow_v17=True)
            with self.assertRaises(ValueError):load_checkpoint(path,allow_v17=True,expected_optimizer="SGD")
            u=load_checkpoint(path,allow_v17=True,expected_optimizer=opt)
            for i in range(6):
                rows=np.arange(4)+4*i
                self.assertEqual(t.step(game,td,rows),u.step(game,td,rows))
            for p,q in zip(t.model.parameters(),u.model.parameters()):
                torch.testing.assert_close(p,q,atol=0,rtol=0)
                torch.testing.assert_close(t.optimizer.state.get(p,{}),u.optimizer.state.get(q,{}),atol=0,rtol=0)
            torch.testing.assert_close(t.swa_model.state_dict(),u.swa_model.state_dict(),atol=0,rtol=0)
            print("EXACT_OPTIMIZER_RESUME",opt,u.state["global_step_samples"],flush=True)

    def test_paired_feedback(self):
        args="--archive x --out y --cycles 2 --games-per-mode 1 --playouts 3 --depth 2 --min-rows 1 --max-samples 12 --keep-rows 12 --batch 2 --modes 2".split()
        for tail in (["--leaf-batch","4"],["--gate-maps","1"],["--gate-maps","1","--gate-map-start","1"]):
            with self.assertRaises(ValueError):validate_launch(parser().parse_args(args+tail))
        def provider(cycle):
            a=fixture(2);a.match.S.maxTick=24
            yield a,"training-"+str(cycle),111+cycle
        a=fixture(2);a.match.S.maxTick=20
        gate=[("validation",a)]
        t=TrainerStep(build_model("b2c16"),2,optimizer_name="AdamW",swa_period=12)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"pilot"
            t,reports=run_cycles(t,"b2c16",out,provider,cycles=2,playouts=3,depth=2,min_rows=1,
                max_samples=12,keep_rows=12,leaf_batch=2,disk_window=True,gate_maps=gate)
            self.assertEqual(reports[0]["next_producer_fingerprint"],reports[1]["producer_fingerprint"])
            for i,r in enumerate(reports):
                self.assertEqual(r["max_live_batch_rows"],4)
                self.assertTrue(r["gate_replay_verified"])
                self.assertEqual(r["gate_games"],2)
                self.assertEqual(r["selected_checkpoint"],"baseline.ckpt")
                self.assertEqual(r["selected_samples"],0)
                folder=out/f"cycle-{i:04d}"
                result=json.loads((folder/"gate.json").read_text())
                result["results"][0]["terminal_hash"]="0"*64
                with self.assertRaisesRegex(ValueError,"replay mismatch"):
                    verify_pairs(result,gate,r["challenger_fingerprint"],r["producer_fingerprint"],123)
            self.assertEqual(t.state["global_step_samples"],0)
            print("REPLAYED_TWO_PAIRED_GATES",reports[-1]["selected_checkpoint"],flush=True)

if __name__=="__main__":unittest.main(verbosity=2)
