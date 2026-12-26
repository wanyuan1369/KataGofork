"""Two real V17 generations; official optimizer and SWA, persisted/reloaded."""
import tempfile,unittest
from pathlib import Path
import torch
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.synchronous_training import run_cycles,upstream_defaults
from katatank.test_native_arena import fixture
from katatank.checkpoint import load_checkpoint
class CycleSmoke(unittest.TestCase):
    def test_two_actual_v17_generations(self):
        torch.manual_seed(787);torch.set_num_threads(2)
        name="b7c96h3tfrs-fson-silu";t=TrainerStep(build_model(name),4,swa_period=24)
        self.assertEqual(upstream_defaults()["NUM_GAMES_PER_CYCLE"],500)
        def provider(cycle):
            for n in (2,4,6):
                a=fixture(n);a.match.S.maxTick=8
                yield a,f"fixture-{cycle}-{n}",123+cycle*10+n
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"cycles"
            t,reports=run_cycles(t,name,root,provider,cycles=2,playouts=2,depth=1,min_rows=1,max_samples=24,keep_rows=48)
            x,y=reports
            self.assertEqual((x["trained_samples"],y["trained_samples"]),(24,24))
            self.assertEqual(y["producer_fingerprint"],x["next_producer_fingerprint"])
            self.assertNotEqual(x["producer_fingerprint"],y["producer_fingerprint"])
            self.assertEqual(y["window_rows"],48)
            self.assertEqual(y["swa_snapshots"],2)
            self.assertEqual(t.state["global_step_samples"],48)
            self.assertEqual(y["status"],"RESEARCH_CANDIDATE_NOT_GATED")
            with self.assertRaisesRegex(ValueError,"V17 checkpoint"):load_checkpoint(root/"cycle-0001"/"candidate.ckpt")
            print("REAL_V17_TWO_GENERATION_LOOP",[(r["cycle"],r["trained_samples"],r["window_rows"],r["swa_snapshots"]) for r in reports],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
