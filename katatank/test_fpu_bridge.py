import math
import random
import tempfile
import unittest
from katatank.fpu_bridge import Params,build_fpu,evaluate

class FpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.dll=build_fpu(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_original_formula_randomized(self):
        rng=random.Random(20261226)
        for i in range(1000):
            p=Params(.4,2,.5,.6,.3,.2,.4,.1,.2,1,.1,.2,i%2)
            n=rng.randrange(1,100);w=.5+rng.random()*100
            u=rng.uniform(-1,1);sq=u*u+rng.random()*.5
            nn=rng.uniform(-1,1);mass=rng.random();white=(i//2)%2;root=(i//4)%2
            result=evaluate(self.dll,p,n,w,u,sq,nn,white,root,mass)
            std=.4 if w<=1 else math.sqrt(max(0,((u*u+.16)*2+sq*w)/(2+w-1)-u*u))
            if p.fpuParentWeightByVisitedPolicy:
                a=min(1,mass**.6);parent=a*u+(1-a)*nn
            else:parent=.3*nn+.7*u
            fpu=parent+(-1 if white else 1)*(.2 if root else .4)*math.sqrt(mass)
            fpu+=((-1.3 if white else 1.3)-fpu)*(.1 if root else .2)
            for actual,expected in zip(result,(fpu,u,w/n,1+.5*(std/.4-1))):
                self.assertAlmostEqual(actual,expected,places=10)
    def test_perspective_symmetry(self):
        p=Params(.4,2,.5,.6,.3,.2,.4,.1,.2,1,.1,.2,1)
        a=evaluate(self.dll,p,4,3,.2,.1,.4,1,0,.5)
        b=evaluate(self.dll,p,4,3,-.2,.1,-.4,0,0,.5)
        self.assertAlmostEqual(a[0],-b[0]);self.assertAlmostEqual(a[3],b[3])
    def test_invalid_preconditions(self):
        p=Params(.4,2,.5,.6,.3,.2,.4,.1,.2,1,.1,.2,1)
        with self.assertRaises(ValueError):evaluate(self.dll,p,0,1,0,0,0,1,0,.5)
