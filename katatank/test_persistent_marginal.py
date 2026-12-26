import tempfile,unittest
import numpy as np
from katatank.recompute_bridge import build_recompute,Params,Direct,Child,PersistentMarginal,recompute
def zero(*args):return 0.
def params():
    return Params(valueWeightExponent=.5,noisePruneUtilityScale=.15,noisePruningCap=1e50,chosenMovePrune=1,winLossUtilityFactor=1,subtreeValueBiasWeightExponent=.5,uncertaintyExponent=1,uncertaintyCoeff=.2,uncertaintyMaxWeight=8,evalCacheMinVisits=100,white=1,isRoot=1)
class PersistentTests(unittest.TestCase):
    def test_live_native_parent_matches_original_recompute_each_step(self):
        with tempfile.TemporaryDirectory() as d:
            dll=build_recompute(d);p=params();direct=Direct(.6,.4,0,0,0,0,0,0);prior=[.2,.3,.5]
            rng=np.random.default_rng(991);history=[[] for _ in prior]
            with PersistentMarginal(dll,p,direct,prior) as node:
                self.assertEqual(node.snapshot["visits"],1)
                for step in range(100):
                    a=int(rng.integers(3));history[a].append(float(rng.uniform(-1,1)))
                    cs={}
                    for k,values in enumerate(history):
                        if values:
                            n=len(values);mean=float(np.mean(values));sq=float(np.mean(np.square(values)))
                            cs[k]=Child(n,n,mean,0,0,0,0,mean,sq,n,n,prior[k])
                    actual=node.update(cs);ref,_=recompute(dll,p,list(cs.values()),direct,None,zero,zero)
                    self.assertEqual(actual["visits"],step+2)
                    for k in ref:
                        if k!="visits":self.assertAlmostEqual(actual[k],ref[k],places=10,msg=k)
                    with self.assertRaises(ValueError):node.update(cs)
