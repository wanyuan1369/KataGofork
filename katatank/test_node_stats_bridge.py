import math
import random
import tempfile
import unittest
from katatank.node_stats_bridge import build_node_stats,PlayerStats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu,Params,evaluate

class NodeStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.lib=build_node_stats(cls.temp.name)
        cls.puct=build_puct(cls.temp.name)
        cls.fpu=build_fpu(cls.temp.name)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_weighted_leaf_statistics_and_edge_share(self):
        rng=random.Random(20261226)
        for n in (2,4,6):
            samples=[]
            with PlayerStats(self.lib,n) as s:
                for k in range(1000):
                    w=.1+rng.random()*4
                    rows=[]
                    for i in range(n):
                        a=rng.uniform(-1,1);u=rng.uniform(-1,1)
                        rows.append((a,0.,a,a*a,a,u))
                    s.append(rows,w);samples.append((w,rows))
                total=sum(w for w,_ in samples);sq=sum(w*w for w,_ in samples)
                for seat in range(n):
                    v=s.snapshot(seat,173)
                    self.assertEqual(v["visits"],1000)
                    self.assertAlmostEqual(v["weightSum"],total,places=8)
                    self.assertAlmostEqual(v["weightSqSum"],sq,places=8)
                    for i,key in enumerate(("winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg","utilityAvg")):
                        self.assertAlmostEqual(v[key],sum(w*r[seat][i] for w,r in samples)/total,places=10)
                    self.assertAlmostEqual(v["utilitySqAvg"],sum(w*r[seat][5]**2 for w,r in samples)/total,places=10)
                    self.assertAlmostEqual(v["childWeight"],total*.173,places=8)
                    self.assertAlmostEqual(v["childWeightSq"],sq*.173*.173,places=8)
    def test_empty_and_invalid_atomic(self):
        with PlayerStats(self.lib,2) as s:
            before=s.snapshot(0,0)
            self.assertEqual(before["childWeight"],0)
            with self.assertRaises(ValueError):s.append([(0,0,0,0,0,0),(0,0,0,0,0,float("nan"))],1)
            self.assertEqual(s.snapshot(0,0),before)
            self.assertEqual(s.snapshot(1,0),before)
            with self.assertRaises(ValueError):s.append([(0,0,0,0,0,0)]*2,0)
    def test_statistics_feed_original_fpu_and_puct(self):
        p=Params(.4,2,.5,.6,.3,.2,.4,.1,.2,1,.1,.2,1)
        for n in (2,4,6):
            with PlayerStats(self.lib,n) as s:
                for k in (1,2,3):
                    s.append([(0,0,0,0,0,(i/(n-1)*2-1)*k/3) for i in range(n)],k)
                values=[]
                for i in range(n):
                    a=s.snapshot(i,2)
                    fpu,_,_,stdev=evaluate(self.fpu,p,int(a["visits"]),a["weightSum"],a["utilityAvg"],a["utilitySqAvg"],a["utilityAvg"],1,0,.5)
                    scale=self.puct.kt_scale(a["weightSum"],stdev,1,0,500)
                    values.append(self.puct.kt_select(scale,.4,a["childWeight"],fpu,1))
                self.assertTrue(all(math.isfinite(v) for v in values))
                self.assertGreater(values[-1],values[0])

if __name__=="__main__":unittest.main()
