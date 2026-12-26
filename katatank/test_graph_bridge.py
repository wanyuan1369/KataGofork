import hashlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from katatank.graph_bridge import GraphTable,build_graph,state_key
from katatank.test_native_arena import fixture
from katatank.node_stats_bridge import build_node_stats,PlayerStats

class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.dll=build_graph(cls.temp.name)
        cls.stats=build_node_stats(cls.temp.name)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_original_hash_and_exact_state_reuse(self):
        for n in (2,4,6):
            a=fixture(n);b=a.clone();ctx=b"test:fixed-model:joint-boundary"
            with GraphTable(self.dll) as g:
                digest=hashlib.sha256(state_key(a,ctx)).digest()
                self.assertEqual(g.hash(a,ctx),tuple(int.from_bytes(digest[i:i+8],"big") for i in (0,8)))
                root=g.intern(a,ctx)
                self.assertEqual(root,g.intern(b,ctx))
                self.assertNotEqual(root,g.intern(b,b"other-context"))
                a.advance([{}]*n);b.advance([{}]*n)
                self.assertEqual(g.intern(a,ctx),g.intern(b,ctx))
                self.assertNotEqual(root,g.intern(a,ctx))
                b.match.changes_left[0]=0
                self.assertNotEqual(g.intern(a,ctx),g.intern(b,ctx))
                b=a.clone();b.match.S.tanks[0].hp-=1
                self.assertNotEqual(g.intern(a,ctx),g.intern(b,ctx))
    def test_concurrent_reuse_and_distinct_states(self):
        a=fixture(6)
        with GraphTable(self.dll,4) as g,ThreadPoolExecutor(max_workers=8) as pool:
            ids=list(pool.map(lambda i:g.intern(a,b"model:"+str(i%16).encode()),range(512)))
            self.assertEqual(len(set(ids)),16)
            for i,x in enumerate(ids):self.assertEqual(x,ids[i%16])
    def test_native_state_to_original_stats(self):
        # Integration smoke: use one original statistics object for a reused
        # table identity. Actual upstream graph backup is NOT yet wired.
        a=fixture(4);b=a.clone()
        with GraphTable(self.dll) as g,PlayerStats(self.stats,4) as s:
            nodes={g.intern(a,b"test"):s}
            same=nodes[g.intern(b,b"test")]
            same.append([(0,0,0,0,0,.25)]*4,2)
            self.assertEqual(s.snapshot(0,1)["visits"],1)
            self.assertEqual(s.snapshot(3,1)["utilityAvg"],.25)
            self.assertEqual(s.snapshot(0,1)["childWeight"],2)
            with self.assertRaises(ValueError):g.intern(a,b"")
if __name__=="__main__":unittest.main()
