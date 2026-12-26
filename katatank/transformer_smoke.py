"""Actual native tank inputs through unmodified upstream V17 transformer blocks.
No production training, deployment or strength claim.
"""
import unittest
import numpy as np
import torch
from katatank.nn_model import build_model,forward,TRANSFORMER_CONFIGS
from katatank.nn_features import encode,ACTION_COUNT
from katatank.test_native_arena import fixture
from katatank.simultaneous_search import NetworkEvaluator

class TransformerSmoke(unittest.TestCase):
    def test_actual_tank_states_and_gradients(self):
        torch.manual_seed(512);torch.set_num_threads(2)
        rows=[]
        for n in (2,4,6):
            a=fixture(n);rows.append(encode(a,0))
            for _ in range(15):a.advance([{}]*n)
            rows.append(encode(a,0))
        inputs=list(map(torch.from_numpy,map(np.stack,zip(*rows))))
        sp,g,l,cell,prep=inputs
        for name in TRANSFORMER_CONFIGS:
            model=build_model(name)
            self.assertEqual(model.config["version"],17)
            self.assertEqual(model.get_norm_kind(),"fixscaleonenorm")
            self.assertEqual(model.activation,"silu")
            from katago.train.model_pytorch import TransformerAttentionBlock,TransformerFFNBlock
            attention=[b for b in model.modules() if isinstance(b,TransformerAttentionBlock)]
            ffn=[b for b in model.modules() if isinstance(b,TransformerFFNBlock)]
            expected=7 if name.startswith("b7") else 10
            self.assertEqual(len(attention),expected);self.assertEqual(len(ffn),expected)
            model.train()
            logits,value,raw=forward(model,*inputs)
            self.assertEqual(tuple(logits.shape),(6,6,ACTION_COUNT))
            self.assertEqual(tuple(value.shape),(6,3))
            self.assertTrue(torch.isfinite(logits[:,0][l]).all())
            self.assertTrue(torch.isneginf(logits[:,0][~l]).all())
            td=model.postprocess_output(raw)[0][2]
            # Artificial targets for a gradient test only.
            loss=torch.nn.functional.cross_entropy(logits[:,0],l.to(torch.int64).argmax(1))+value.square().mean()+td.square().mean()
            loss.backward()
            for block in attention+ffn:
                grads=[p.grad for p in block.parameters() if p.grad is not None]
                self.assertTrue(grads)
                self.assertTrue(all(torch.isfinite(v).all() for v in grads))
                self.assertTrue(any(v.abs().sum()>0 for v in grads))
            model.eval();e=NetworkEvaluator(model)
            a=fixture(6);direct,priors=e(a)
            np.testing.assert_allclose(priors.sum(1),1,atol=1e-6)
            self.assertEqual(len(direct),6)
            self.assertTrue(np.isfinite(priors).all())
            print("V17_TRANSFORMER_SMOKE",name,len(attention),sum(p.numel() for p in model.parameters()),float(loss.detach()),flush=True)
if __name__=="__main__":unittest.main(verbosity=2)
