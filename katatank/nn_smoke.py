"""Explicit model forward/backward smoke, not self-play training."""
import unittest
import numpy as np
import torch
from katatank.nn_features import encode,ACTION_COUNT,SPATIAL,GLOBAL,POS_LEN
from katatank.nn_model import build_model,forward
from katatank.test_native_arena import fixture

class NNSmoke(unittest.TestCase):
    def test_features_and_legal_mask(self):
        for n in (2,4,6):
            a=fixture(n)
            sp,g,l,i,p=encode(a,0)
            self.assertEqual(sp.shape,(SPATIAL,POS_LEN,POS_LEN))
            self.assertEqual(g.shape,(GLOBAL,))
            self.assertTrue(p);self.assertEqual(int(l.sum()),6)
            sp2,g2,_,_,_=encode(a.clone(),0)
            np.testing.assert_array_equal(sp,sp2);np.testing.assert_array_equal(g,g2)
            for _ in range(15):a.advance([{}]*n)
            sp,g,l,i,p=encode(a,0)
            self.assertFalse(p);self.assertEqual(int(l.sum()),30)
            self.assertTrue(np.isfinite(sp).all());self.assertTrue(np.isfinite(g).all())
            self.assertEqual(sp[0].reshape(-1)[i],1)
    def test_original_model_forward_backward(self):
        torch.manual_seed(123);torch.set_num_threads(2)
        rows=[]
        for n in (2,4,6):
            a=fixture(n);rows.append(encode(a,0))
            for _ in range(15):a.advance([{}]*n)
            rows.append(encode(a,0))
        sp,g,l,i,p=map(np.stack,zip(*rows))
        sp,g,l,i,p=map(torch.from_numpy,(sp,g,l,i,p))
        m=build_model("b2c16") # upstream tiny config ONLY for CI smoke.
        logits,value,raw=forward(m,sp,g,l,i,p)
        self.assertEqual(tuple(logits.shape),(6,6,ACTION_COUNT))
        self.assertEqual(tuple(value.shape),(6,3))
        self.assertTrue(torch.isfinite(logits[:,0,:][l]).all())
        self.assertTrue(torch.isneginf(logits[:,0,:][~l]).all())
        # Artificial targets ONLY to verify gradients; not a training target.
        targets=l.to(torch.int64).argmax(1)
        loss=torch.nn.functional.cross_entropy(logits[:,0,:],targets)+value.square().mean()
        loss.backward()
        for param in (m.conv_spatial.weight,m.linear_global.weight,m.policy_head.conv2p.weight,m.policy_head.linear_pass2.weight,m.value_head.linear_valuehead.weight):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum()),0)
        self.assertEqual(len(m.blocks),2)
if __name__=="__main__":unittest.main(verbosity=2)
