import math
import tempfile
import unittest
import numpy as np
from katatank.duel_root_prior import Stream,compile_at
from katatank.root_prior_search import RootPriorConfig,RootPriorContext

def scalar_alpha(tinted,legal):
    logs=[math.log(min(.01,x)+1e-20) for x,l in zip(tinted,legal) if l]
    avg=sum(logs)/len(logs);pos=[max(0.,x-avg) for x in logs];s=sum(pos)
    a=iter([.5*(v/s+1/len(pos)) if s>0 else 1/len(pos) for v in pos])
    return [next(a) if l else 0. for l in legal]

class RootPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.lib=compile_at(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_temp_alpha_order_and_zeros(self):
        s=Stream(self.lib,73)
        try:
            p=[.95,.05,0,0];legal=[1,1,1,0]
            r=s.apply(p,legal,is_root=True,temp=5,noise=True)
            expected=np.power(p[:3],1/5);expected/=expected.sum()
            np.testing.assert_allclose(r['post_temperature'][:3],expected,rtol=2e-6)
            np.testing.assert_allclose(r['alpha_fraction'],scalar_alpha(r['post_temperature'],legal),rtol=1e-12)
            self.assertGreater(r['root_policy'][2],0);self.assertEqual(r['root_policy'][3],0)
            self.assertAlmostEqual(sum(r['root_policy']),1.,6)
            # Nontrivial alpha change under temperature (low-probability region).
            p=[.999,.001,0,0]
            r=s.apply(p,legal,is_root=True,temp=.4,noise=True)
            self.assertFalse(np.allclose(scalar_alpha(p,legal),r['alpha_fraction'],rtol=1e-6))
        finally:s.close()
    def test_no_draw_nonroot_and_repeat(self):
        args=dict(temp=2.,noise=True)
        a,b,c=(Stream(self.lib,i) for i in (4,4,5))
        p=[.1,.9,0];l=[1,1,0]
        try:
            x=a.apply(p,l,is_root=False,**args)
            self.assertEqual(x['root_policy'],x['raw']);self.assertIsNone(x['noise_call'])
            self.assertEqual(a.noise_calls,0)
            for i in range(3):
                x=a.apply(p,l,is_root=True,**args);y=b.apply(p,l,is_root=True,**args);z=c.apply(p,l,is_root=True,**args)
                self.assertEqual(x['noise_call'],i);self.assertEqual(x['root_policy'],y['root_policy'])
                self.assertNotEqual(x['root_policy'],z['root_policy'])
        finally:
            for st in (a,b,c):st.close()
    def test_invalid_values_and_masks(self):
        a=Stream(self.lib,6)
        try:
            for field in ('temp','concentration','mix'):
                for number in (float('inf'),float('-inf'),float('nan')):
                    kw=dict(temp=1.,concentration=10.83,mix=.25);kw[field]=number
                    with self.assertRaises(ValueError):a.apply([.2,.8],[1,1],is_root=True,noise=True,**kw)
            for p,l in (([1.,0],[0,1]),([1,0],[1,2]),([0,0],[1,1]),([float('nan'),1],[1,1])):
                with self.assertRaises(ValueError):a.apply(p,l,is_root=True,temp=1.,noise=True)
            self.assertEqual(a.noise_calls,0)
        finally:a.close()
        with self.assertRaises(ValueError):RootPriorContext(self.lib,(1,1),RootPriorConfig(1.,True))
        with self.assertRaises(ValueError):RootPriorConfig(float('inf'),True)
    def test_numpy_bool_ctypes_compatibility(self):
        a,b=Stream(self.lib,113),Stream(self.lib,113)
        try:
            p=[.7,.3,0.];mask=[True,True,False]
            one=a.apply(p,np.asarray(mask,dtype=np.bool_),is_root=True,temp=1.1,noise=True)
            two=b.apply(p,[1,1,0],is_root=True,temp=1.1,noise=True)
            self.assertEqual(one,two)
        finally:a.close();b.close()
    def test_uniform_alpha(self):
        a=Stream(self.lib,8)
        try:
            x=a.apply([.5,.5,0],[1,1,0],is_root=True,temp=1.,noise=True)
            self.assertEqual(x['alpha_fraction'],[.5,.5,0.])
        finally:a.close()
if __name__=='__main__':unittest.main()
