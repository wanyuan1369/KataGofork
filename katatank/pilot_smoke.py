"""Pilot CLI guard and actual new-window checkpoint continuation."""
import tempfile,unittest
from pathlib import Path
import torch
from katatank.synchronous_training import parser,validate_launch,run_cycles
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint
from katatank.test_native_arena import fixture
class PilotSmoke(unittest.TestCase):
    def test_launch_limits(self):
        args="--archive x --out y --cycles 1 --games-per-mode 1 --playouts 2 --depth 1 --min-rows 1 --max-samples 24 --keep-rows 24 --batch 4".split()
        self.assertEqual(validate_launch(parser().parse_args(args+["--modes","2"])).modes,[2])
        for tail in (["--modes","2","2"],["--resume","x"],["--max-memory-mib","1"],["--map-start","-1"]):
            with self.assertRaises(ValueError):validate_launch(parser().parse_args(args+tail))
        self.assertEqual(validate_launch(parser().parse_args(args+["--resume","x","--map-start","1"])).map_start,1)
    def test_real_new_window_continuation(self):
        torch.manual_seed(712);torch.set_num_threads(2)
        name="b2c16";t=TrainerStep(build_model(name),2,auxiliary=True,trajectory_auxiliary=True)
        with tempfile.TemporaryDirectory() as d:
            def provider(cycle):
                a=fixture(2);a.match.S.maxTick=24
                yield a,"fixture-a",100
            def next_provider(cycle):
                a=fixture(2);a.match.S.maxTick=24
                yield a,"fixture-b",101
            a=Path(d)/"a";b=Path(d)/"b"
            kw=dict(cycles=1,playouts=2,depth=1,min_rows=1,max_samples=12,keep_rows=12,progress=True)
            t,x=run_cycles(t,name,a,provider,**kw)
            t=load_checkpoint(a/"cycle-0000"/"candidate.ckpt")
            t,y=run_cycles(t,name,b,next_provider,**kw)
            self.assertEqual(y[0]["producer_fingerprint"],x[0]["next_producer_fingerprint"])
            self.assertEqual(y[0]["cumulative_samples"],24)
            self.assertEqual(y[0]["window_rows"],12)
            print("PILOT_NEW_WINDOW_RESUME",y[0]["cumulative_samples"],flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
