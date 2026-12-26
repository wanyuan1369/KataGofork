import math,random,tempfile,unittest
from katatank.backup_bridge import build_backup,aggregate,Child,Params
from katatank.node_stats_bridge import build_node_stats,PlayerStats
class BackupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.dll=build_backup(cls.tmp.name);cls.stats=build_node_stats(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_weighted_aggregation(self):
        rng=random.Random(20261226)
        for _ in range(1000):
            cs=[]
            for i in range(rng.randrange(1,8)):
                u=rng.uniform(-1,1);w=rng.uniform(.1,20);e=rng.uniform(.01,w)
                cs.append(Child(10,u,0,u,u*u,u,u,u*u,w,w*w/10,e,.1))
            s=(.6,.2,.1,.4,.2,.3,.5);sw=2
            out,weights=aggregate(self.dll,Params(0,1,10,0,0,0,0,0),cs,s,sw)
            total=sum(c.weightAdjusted for c in cs)+sw
            self.assertAlmostEqual(out[7],total)
            self.assertAlmostEqual(out[5],(sum(c.utilityAvg*c.weightAdjusted for c in cs)+s[6]*sw)/total)
            self.assertAlmostEqual(out[8],sum((c.weightAdjusted/c.weightSum)**2*c.weightSqSum for c in cs)+sw**2)
    def test_original_noise_and_downweight(self):
        cs=[Child(10,.8,0,0,0,0,.8,.64,10,10,10,.9),Child(10,-.8,0,0,0,0,-.8,.64,10,10,10,.1)]
        s=(.5,.5,0,0,0,0,0)
        _,w=aggregate(self.dll,Params(0,.5,100,0,0,1,0,0),cs,s,1)
        expected=10-(10-2*10*float(__import__('ctypes').c_float(.1).value)/float(__import__('ctypes').c_float(.9).value))*(1-math.exp(-1.6/.5))
        self.assertAlmostEqual(w[1],expected)
        _,w=aggregate(self.dll,Params(1,.5,100,0,0,0,0,0),cs,s,1)
        self.assertGreater(w[0],w[1]);self.assertAlmostEqual(sum(w),20)
    def test_native_stats_each_seat(self):
        for n in (2,4,6):
            with PlayerStats(self.stats,n) as st:
                st.append([(0,0,0,0,0,i/(n-1)) for i in range(n)],2)
                for i in range(n):
                    x=st.snapshot(i,1)
                    c=Child(int(x['visits']),*[x[k] for k in ("winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg","utilityAvg","utilitySqAvg","weightSum","weightSqSum","childWeight")],1)
                    result,_=aggregate(self.dll,Params(0,1,1,0,0,0,0,0),[c],(0,0,0,0,0,0,0),1)
                    self.assertAlmostEqual(result[5],2*x['utilityAvg']/3)
