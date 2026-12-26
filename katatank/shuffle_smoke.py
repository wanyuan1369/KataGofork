"""Regression tests for upstream disk shuffle, independent of private data."""
from pathlib import Path
import tempfile,unittest
import numpy as np
from katatank.two_phase_shuffle import shuffle_refs,validate_shuffle

class ShuffleSmoke(unittest.TestCase):
    def test_wave_order_and_sampling(self):
        counts={4:8,3:5,1:7,0:12}
        with tempfile.TemporaryDirectory() as root:
            def run(workers,waves,keep):
                return shuffle_refs(root,counts,31,keep,workers,memory_bytes=2**20,disk_bytes=2**20,
                                    group_rows=5,bucket_rows=8,file_rows=4,waves=waves)
            state=np.random.get_state()
            for waves in (1,3):
                full=run(1,waves,32)
                self.assertEqual(set(map(tuple,full)),{(i,j) for i,n in counts.items() for j in range(n)})
                # Group-level round(8/2)+round(5/2)+round(7/2)+round(12/2)
                partial=run(2,waves,16)
                np.testing.assert_array_equal(run(1,waves,16),partial)
                self.assertEqual(len(set(map(tuple,partial))),16)
                self.assertTrue(set(map(tuple,partial))<=set(map(tuple,full)))
            for old,new in zip(state,np.random.get_state()):np.testing.assert_equal(old,new)
            self.assertEqual(list(Path(root).iterdir()),[])

    def test_reject_and_cleanup(self):
        for args in ((1,1,False),(0,2,True),(True,1,True),(13,1,True),(2,0,True)):
            with self.assertRaises(ValueError):validate_shuffle(*args)
        with tempfile.TemporaryDirectory() as root:
            for mem,disk,error in ((1,2**20,"reference budget"),(2**20,1,"scratch budget"),(2**20,2**20,"empty")):
                with self.assertRaisesRegex(ValueError,error):
                    shuffle_refs(root,{3:1,2:1,1:1},17,1,1,memory_bytes=mem,disk_bytes=disk,group_rows=1)
            self.assertEqual(list(Path(root).iterdir()),[])

    def test_verified_window_training(self):
        import torch
        from katatank.nn_model import build_model
        from katatank.trainer_step import TrainerStep
        from katatank.synchronous_training import run_cycles
        from katatank.test_native_arena import fixture
        torch.manual_seed(7);torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            def provider(cycle):
                a=fixture(2);a.match.S.maxTick=24
                yield a,"fixture",101
            trainer=TrainerStep(build_model("b2c16"),2,auxiliary=True,trajectory_auxiliary=True,optimistic=True)
            _,rows=run_cycles(trainer,"b2c16",Path(d)/"run",provider,cycles=1,playouts=2,depth=1,
                min_rows=1,max_samples=12,keep_rows=12,disk_window=True,shuffle_workers=2,shuffle_waves=3)
            self.assertEqual([rows[0][k] for k in ("shuffle_workers","shuffle_waves","shuffled_rows","trained_samples")],[2,3,12,12])
            self.assertNotEqual(rows[0]["raw_before"],rows[0]["raw_after"])

if __name__=="__main__":unittest.main(verbosity=2)
