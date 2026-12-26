import tempfile
import unittest
from katatank.graph_bridge import GraphTable,build_graph
from katatank.edge_bridge import build_edge
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu,Params as FpuParams
from katatank.child_selection import build_selection,Params as SelectionParams
from katatank.recompute_bridge import build_recompute,Direct,Params
from katatank.search_path import SearchPath
from katatank.test_native_arena import fixture

def zero(*args):return 0.
def params():
    return Params(valueWeightExponent=0,noisePruneUtilityScale=.5,noisePruningCap=10,
      winLossUtilityFactor=1,subtreeValueBiasWeightExponent=1,uncertaintyExponent=1,
      uncertaintyCoeff=1,uncertaintyMaxWeight=4,evalCacheMinVisits=10,white=1)
def evaluator(a,seat):
    # Synthetic fixed direct output, NOT a learned evaluator or reward choice.
    return Direct(.5,.5,0,0,0,0,0,0)
def propose(a,seat):
    for move in (-1,1):
        acts=[{} for _ in range(a.n)];acts[seat]={"move":move}
        yield acts,.5

class PathTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();d=cls.tmp.name
        cls.graph=build_graph(d);cls.edge=build_edge(d);cls.puct=build_puct(d)
        cls.fpu=build_fpu(d);cls.sel=build_selection(d);cls.back=build_recompute(d)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def make(self,table,seat=0,depth=3,ev=evaluator,prop=propose,p=None):
        return SearchPath(table,self.edge,self.puct,self.fpu,self.sel,self.back,ev,prop,zero,zero,seat,b"test fixture",depth,
            p or params(),FpuParams(.4,2,.5,.6,0,0,0,0,0,1,0,0,1),
            SelectionParams(1,1,0,0,0,0,0),(1,0,500))
    def test_recursive_native_path_all_modes(self):
        for n in (2,4,6):
            a=fixture(n)
            for _ in range(15):a.advance([{}]*n)
            before=a.native_state_bytes()
            with GraphTable(self.graph) as table:
                s=self.make(table);r=s.run(a,24)
                self.assertEqual(r["root_visits"],24)
                self.assertEqual(sum(r["edge_visits"]),23)
                self.assertEqual(r["max_depth"],3)
                self.assertGreater(r["nodes"],3)
                for node in s.nodes.values():
                    if node.candidates:
                        self.assertEqual(node.stats["visits"],1+sum(s.graph.edges[e] for e in node.edges.values()))
                self.assertEqual(a.native_state_bytes(),before)
    def test_transposition_catchup(self):
        a=fixture(4);a.match.S.tanks[3].alive=0
        def choices(a,seat):
            for m in (-1,1):yield [{},{},{},{"move":m}],.5
        with GraphTable(self.graph) as table:
            s=self.make(table,prop=choices);r=s.run(a,16)
            root=s.nodes[s.root];self.assertEqual(len(root.edges),2)
            self.assertEqual(root.edges[0][2],root.edges[1][2])
            self.assertGreater(r["catchups"],0)
            self.assertEqual(sum(r["edge_visits"]),15)
    def test_terminal_and_unsupported_live_state(self):
        a=fixture(2)
        for _ in range(15):a.advance([{}]*2)
        a.match.S.maxTick=a.tick+4
        terminal_calls=[]
        def ev(x,i):
            if x.terminal:terminal_calls.append(x.scores())
            return evaluator(x,i)
        with GraphTable(self.graph) as table:
            s=self.make(table,ev=ev);r=s.run(a,8)
            self.assertTrue(terminal_calls);self.assertEqual(r["max_depth"],1)
            self.assertEqual(r["root_visits"],8)
            p=params();p.enableBias=1
            with self.assertRaises(ValueError):self.make(table,p=p)
