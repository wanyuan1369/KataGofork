import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.trajectory import collect,UniformFixture,ModelPrior,save,read,value_smoke_loss,model_fingerprint
from katatank.test_native_arena import fixture

class TrajectoryTests(unittest.TestCase):
    def test_full_referee_games_all_modes_and_npz(self):
        for n in (2,4,6):
            a=fixture(n);before=a.native_state_bytes()
            d=collect(a,UniformFixture(),100+n,"synthetic-"+str(n),sample_stride=15)
            self.assertEqual(a.native_state_bytes(),before)
            self.assertGreater(int(d["end_tick"]),60)
            self.assertAlmostEqual(float(d["terminal_points"].sum()),50*n,places=3)
            np.testing.assert_allclose(d["prior"].sum(1),1,atol=1e-6)
            self.assertTrue(d["legal"][np.arange(len(d["chosen"])),d["chosen"]].all())
            np.testing.assert_allclose((d["pairwise_outcome"][:,0]+d["pairwise_outcome"][:,2]/2)*100,
                d["terminal_points"][d["seat"]],atol=1e-4)
            self.assertNotIn("search_visits",d)
            with tempfile.TemporaryDirectory() as t:
                p=Path(t)/"game.npz";save(p,d);restored=read(p)
                for k in d:np.testing.assert_array_equal(d[k],restored[k])
                with self.assertRaises(FileExistsError):save(p,d)
            print("FULL_NATIVE_TRAJECTORY",n,int(d["end_tick"]),int(d["decisions"]),len(d["seat"]),d["terminal_points"].tolist(),flush=True)
    def test_network_prior_real_terminal_and_value_gradient(self):
        torch.manual_seed(123);torch.set_num_threads(2)
        m=build_model("b2c16");p=ModelPrior(m)
        a=fixture(2);a.match.S.maxTick=68 # explicitly shortened integration fixture
        d=collect(a,p,42,"shortened-fixture",sample_stride=1)
        self.assertEqual(int(d["end_tick"]),68)
        self.assertEqual(str(d["source"]),"network_prior")
        self.assertEqual(str(d["model_fingerprint"]),model_fingerprint(m))
        self.assertNotIn("search_visits",d)
        m.train();before=m.value_head.linear_valuehead.weight.detach().clone()
        loss=value_smoke_loss(m,d)
        self.assertTrue(torch.isfinite(loss))
        # An optimizer smoke only; not original KataGo training loop or policy target.
        opt=torch.optim.SGD(m.parameters(),lr=.001)
        opt.zero_grad();loss.backward();opt.step()
        self.assertFalse(torch.equal(before,m.value_head.linear_valuehead.weight))
        self.assertTrue(torch.isfinite(m.value_head.linear_valuehead.weight).all())
        print("NETWORK_VALUE_SMOKE",len(d["seat"]),float(loss.detach()),flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
