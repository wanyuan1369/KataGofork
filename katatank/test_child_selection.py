import random
import tempfile
import unittest
from katatank.child_selection import Params,Input,build_selection,evaluate,from_snapshot
from katatank.node_stats_bridge import build_node_stats,PlayerStats
from katatank.puct_bridge import build_puct

class ChildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.dll=build_selection(cls.tmp.name)
        cls.stats=build_node_stats(cls.tmp.name)
        cls.puct=build_puct(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_random_existing_child_reference(self):
        r=random.Random(20261226);p=Params(1.5,1,.1,.2,0,0,0)
        for i in range(2000):
            a=Input(visits=r.randrange(0,100),edgeVisits=r.randrange(0,100),virtualLosses=r.randrange(0,5),weight=r.random()*100,
                utility=r.uniform(-1,1),scale=r.random()*5,fpu=r.uniform(-1,1),parentWeightPerVisit=1,policy=r.random(),
                white=i%2,countEdgeVisit=(i//2)%2,existing=1)
            w=a.weight*a.edgeVisits/max(a.visits,1) if a.countEdgeVisit else a.weight
            u=a.fpu if a.visits<=0 or w<=0 else a.utility
            if a.virtualLosses:
                v=a.virtualLosses*1.5;u+=((-1.3 if a.white else 1.3)-u)*v/(v+max(.25,w));w+=v
            expected=a.scale*a.policy/(1+w)+(u if a.white else -u)
            self.assertAlmostEqual(evaluate(self.dll,p,a),expected,places=11)
    def test_root_pruning_noise_and_new_child(self):
        a=Input(visits=1,edgeVisits=1,weight=1,utility=.2,scale=2,totalWeight=100,fpu=.1,
                parentWeightPerVisit=1,maxChildWeight=100,upperBoundVisitsLeft=0,policy=.25,white=1,root=1,countEdgeVisit=1,duringSearch=1,existing=1)
        p=Params(1,1,0,0,.5,0,0)
        self.assertEqual(evaluate(self.dll,p,a),-1e40)
        a.existing=0;self.assertEqual(evaluate(self.dll,p,a),-1e40)
        p.futileVisitsThreshold=0;p.rootDesiredPerChildVisitsCoeff=1;a.existing=1
        self.assertEqual(evaluate(self.dll,p,a),1e20)
        p.rootDesiredPerChildVisitsCoeff=0;p.wideRootNoise=.25;a.existing=0;a.noiseDraw=1;a.gaussian=-2
        self.assertAlmostEqual(evaluate(self.dll,p,a),2*.5+.1+.5)
        a.root=0;a.policy=-1;self.assertEqual(evaluate(self.dll,p,a),-1e50)
    def test_actual_stats_feed_selection(self):
        p=Params(1,1,0,0,0,0,0)
        for n in (2,4,6):
            with PlayerStats(self.stats,n) as s:
                s.append([(0,0,0,0,0,i/(n-1)) for i in range(n)],2)
                for i in range(n):
                    snap=s.snapshot(i,1)
                    a=from_snapshot(snap,1,scale=2,fpu=0,parentWeightPerVisit=2,policy=.5,white=1,countEdgeVisit=1,existing=1)
                    self.assertAlmostEqual(evaluate(self.dll,p,a),self.puct.kt_select(2,.5,2,snap["utilityAvg"],1))
