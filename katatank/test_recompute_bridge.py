import math,tempfile,unittest
from katatank.recompute_bridge import build_recompute,recompute,Params,Child,Direct,Cache
from katatank.backup_bridge import build_backup,aggregate,Child as OldChild,Params as OldParams

def params(**overrides):
    p=Params(valueWeightExponent=0,noisePruneUtilityScale=.5,noisePruningCap=10,
             winLossUtilityFactor=1,subtreeValueBiasWeightExponent=1,
             uncertaintyExponent=1,uncertaintyCoeff=1,uncertaintyMaxWeight=4,evalCacheMinVisits=10,white=1)
    for k,v in overrides.items():setattr(p,k,v)
    return p
def children():
    return [Child(10,5,.5,0,.4,.16,.2,.5,.25,10,10,.8),
            Child(8,4,-.25,0,.2,.04,-.2,-.25,.0625,8,8,.2),
            Child(0,0,0,0,0,0,0,0,0,0,0,0)]
def direct():return Direct(.5,.25,.25,.5,.25,.1,.25,.5)
def zero(*args):return 0.
class RecomputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.dll=build_recompute(cls.temp.name);cls.old=build_backup(cls.temp.name)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_full_body_matches_previous_aggregate(self):
        for exponent in (0,1):
            for noise in (0,1):
                cs=children();nn=direct();p=params(valueWeightExponent=exponent,useNoisePruning=noise)
                out,_=recompute(self.dll,p,cs,nn,None,zero,zero)
                old=[OldChild(c.visits,c.winLossValueAvg,c.noResultValueAvg,c.scoreMeanAvg,c.scoreMeanSqAvg,c.leadAvg,c.utilityAvg,c.utilitySqAvg,c.weightSum,c.weightSqSum,c.weightSum*c.edgeVisits/c.visits,c.policy) for c in cs if c.visits]
                expected,_=aggregate(self.old,OldParams(exponent,.5,10,0,0,noise,0,0),old,(nn.whiteWinProb,nn.whiteLossProb,nn.whiteNoResultProb,nn.whiteScoreMean,nn.whiteScoreMeanSq,nn.whiteLead,nn.whiteWinProb-nn.whiteLossProb),1)
                for k,v in zip(("winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg","utilityAvg","utilitySqAvg","weightSum","weightSqSum"),expected):self.assertAlmostEqual(out[k],v,places=10)
    def test_uncertainty_cache_and_root_exclusion(self):
        p=params(useUncertainty=1,supportsShorttermError=1,useEvalCache=1,useGraphSearch=1)
        nn=direct();cache=Cache(.75,0,.2,.3,10)
        score=lambda m,sq: .1*m
        a,_=recompute(self.dll,p,[],nn,cache,score,lambda m:.1)
        weight=1/(.25+.1*.5+.25)
        frac=1/(1+3*.1*(1+2*.1*.1))
        self.assertAlmostEqual(a["weightSum"],weight)
        self.assertAlmostEqual(a["winLossValueAvg"],.25+frac*(.75-.25))
        expected=.3+frac*(.75+.1*cache.avgScoreMean-.3)
        self.assertAlmostEqual(a["utilityAvg"],expected)
        p.isRoot=1
        b,_=recompute(self.dll,p,[],nn,cache,score,lambda m:.1)
        self.assertAlmostEqual(b["utilityAvg"],.3)
    def test_bias_visit_cap_and_concurrent_updates(self):
        p=params(visitCap=5,enableBias=1,subtreeValueBiasFactor=.5)
        cs=children();nn=direct()
        a,cap=recompute(self.dll,p,cs,nn,None,zero,zero,updates=200,threads=1)
        b,cap2=recompute(self.dll,p,cs,nn,None,zero,zero,updates=200,threads=8)
        self.assertEqual(a,b);self.assertEqual(cap,cap2)
        self.assertEqual(b["visits"],200);self.assertEqual(b["dirtyCounter"],0)
        self.assertEqual(b["capSize"],2);self.assertAlmostEqual(cap[0],5/9);self.assertAlmostEqual(cap[1],4/9)
        self.assertAlmostEqual(b["biasWeight"],9)
        childUtility=(5*.5+4*(-.25))/9
        self.assertAlmostEqual(b["biasDelta"],(childUtility-.25)*9)
        self.assertAlmostEqual(b["utilityAvg"],(5*.5+4*(-.25)+.25+.5*(childUtility-.25))/10)
    def test_bad_callback_rejected(self):
        with self.assertRaises(RuntimeError):recompute(self.dll,params(),[],direct(),None,lambda a,b:float("nan"),zero)
