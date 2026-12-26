"""Public-only features on real local referee data, hidden perturbation and checkpoint guard."""
import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from katatank.nn_features import encode,encode_public,FEATURE_SCHEMA,TANK_FIELDS,ACTION_COUNT
from katatank.nn_model import build_model,forward
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.test_native_arena import fixture
class PublicSmoke(unittest.TestCase):
    def test_public_json_features_and_private_invariance(self):
        torch.manual_seed(925);torch.set_num_threads(2)
        for n in (2,4,6):
            a=fixture(n)
            for _ in range(16):a.advance([{"fire":True}]*n)
            for seat in range(n):
                obs,conf=a.observation(seat)
                public=encode_public(*json.loads(json.dumps([obs,conf])))
                actual=encode(a,seat)
                for x,y in zip(public,actual):np.testing.assert_array_equal(x,y)
                g=actual[1]
                for j in range(n):
                    base=16+j*TANK_FIELDS
                    self.assertTrue(np.all(g[base+np.array([12,15,16,17])]==0))
                    self.assertTrue(np.all(actual[0][4+j*6+5]==0))
                    if j:self.assertEqual(g[base+14],0)
                b=a.clone()
                for j,t in enumerate(b.match.S.tanks[:n]):
                    t.cooldown+=7;t.inFlight+=1;t.kills+=2;t.elimTick+=9;t.ammoAtElim+=1
                    if j!=seat:t.contactAcc+=5
                for bullet in b.match.S.bullets:
                    if bullet.active:bullet.bounces+=1
                # Public observation excludes these native-only quantities.
                self.assertEqual(b.observation(seat),a.observation(seat))
                for x,y in zip(encode(b,seat),actual):np.testing.assert_array_equal(x,y)
        a=fixture(2);row=encode_public(*a.observation(0))
        m=build_model("b2c16").eval()
        with torch.inference_mode():
            logits,value,_=forward(m,*[torch.from_numpy(np.stack([v])) for v in row])
        self.assertEqual(tuple(logits.shape),(1,6,ACTION_COUNT));self.assertTrue(torch.isfinite(value).all())
    def test_legacy_feature_checkpoint_rejected(self):
        t=TrainerStep(build_model("b2c16"),4)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"new.ckpt";save_checkpoint(t,p,"b2c16")
            ck=torch.load(p,weights_only=True,map_location="cpu")
            self.assertEqual(ck["train_state"]["tank_feature_schema"],FEATURE_SCHEMA)
            load_checkpoint(p)
            del ck["train_state"]["tank_feature_schema"];torch.save(ck,p)
            with self.assertRaises(ValueError):load_checkpoint(p)
        print("PUBLIC_OBSERVATION_BOUNDARY_OK",FEATURE_SCHEMA,flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
