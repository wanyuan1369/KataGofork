"""Original bridge controls plus fail-closed incompatible-label boundary."""
import tempfile,unittest
import numpy as np
from katatank.root_coverage_profile import BASELINE,EXPERIMENT,coefficient
from katatank.child_selection import Params,Input,build_selection,evaluate
from katatank.simultaneous_search import search_decision
class RootCoverage(unittest.TestCase):
    def test_exact_config_and_bridge_controls(self):
        self.assertEqual(coefficient(BASELINE),0.0);self.assertEqual(coefficient(EXPERIMENT),2.0)
        with self.assertRaises(ValueError):coefficient('guessed')
        with tempfile.TemporaryDirectory() as tmp:
            dll=build_selection(tmp);p=Params(3,1,0,0,0,coefficient(EXPERIMENT),0);zero=Params(3,1,0,0,0,0,0)
            kw=dict(visits=1,edgeVisits=1,weight=1,policy=.25,totalWeight=16,utility=0,scale=1,fpu=0,parentWeightPerVisit=1,maxChildWeight=8,white=1,root=1,countEdgeVisit=1,duringSearch=1,existing=1)
            self.assertEqual(evaluate(dll,p,Input(**kw)),1e20)
            self.assertLess(evaluate(dll,zero,Input(**kw)),1e20)
            for key in ('root','duringSearch','countEdgeVisit','existing'):
                self.assertLess(evaluate(dll,p,Input(**dict(kw,**{key:0}))),1e20,key)
            self.assertLess(evaluate(dll,p,Input(**dict(kw,weight=4))),1e20)
    def test_diagnostic_search_cannot_enter_collection(self):
        class Dummy:
            root_coverage_profile=EXPERIMENT
            def __enter__(self):return self
            def __exit__(self,*args):return None
            def run(self,*args):raise AssertionError('training must refuse before run')
        with self.assertRaisesRegex(ValueError,'not training targets'):
            search_decision(None,lambda:Dummy(),8,np.random.default_rng(1))
    def test_independent_pruning_does_not_preserve_joint_support(self):
        roots={(0,0):5,(1,1):5};want_seat0=[5,1];want_seat1=[1,5]
        self.assertEqual(sum(want_seat0),sum(want_seat1))
        self.assertFalse(any([a,b]==want_seat0 and [a,b]==want_seat1 for a in range(roots[0,0]+1) for b in range(roots[1,1]+1)))
