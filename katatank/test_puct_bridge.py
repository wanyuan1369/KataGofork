import math
import random
import tempfile
import unittest
from katatank.puct_bridge import build_puct,select_for_player

class PuctTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.lib=build_puct(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_known_defaults_and_illegal(self):
        self.assertAlmostEqual(self.lib.kt_scale(0,1,1,0,500),.1)
        self.assertEqual(self.lib.kt_select(1,-1,0,0,1),-1e50)
    def test_original_scaling_selection_inverse(self):
        rng=random.Random(20261226)
        for _ in range(1000):
            t=rng.random()*10000;stdev=.1+rng.random()*2
            c=.1+rng.random()*2;clog=rng.random();base=100+rng.random()*900
            p=.01+rng.random()*.99;w=rng.random()*100;u=rng.uniform(-1,1)
            scale=self.lib.kt_scale(t,stdev,c,clog,base)
            expected=(c+clog*math.log((t+base)/base))*math.sqrt(t+.01)*stdev
            self.assertAlmostEqual(scale,expected,places=10)
            for white in (0,1):
                v=self.lib.kt_select(scale,p,w,u,white)
                self.assertAlmostEqual(v,expected*p/(1+w)+(u if white else -u),places=10)
                self.assertAlmostEqual(self.lib.kt_inverse(v,scale,p,u,white),w,places=8)
    def test_perspective_2_4_6(self):
        for n in (2,4,6):
            u=[i/(n-1)*2-1 for i in range(n)]
            for i in range(n):
                self.assertAlmostEqual(select_for_player(self.lib,2,.3,4,u,i),.12+u[i])
        with self.assertRaises(ValueError):select_for_player(self.lib,1,.5,0,[0,1,2],0)
