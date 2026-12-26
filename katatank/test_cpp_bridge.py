import ctypes
import random
import tempfile
import unittest
from katatank.cpp_bridge import build_bridge,Action
from katatank.referee_build import load
from katatank.test_native_arena import fixture

class CppBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.lib=build_bridge(cls.temp.name)
    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
    def advance(self,cpp,actions):
        r=load(); n=cpp.n
        aa=(Action*n)(*[Action(a.get("move",0),a.get("turn",0),int(a.get("fire",False)),
                r.TYPE_IDX[a["tankType"]] if "tankType" in a else -1) for a in actions])
        left=(ctypes.c_int*n)(*cpp.match.changes_left)
        s=cpp.match.S
        result=self.lib.katatank_advance(ctypes.byref(s),ctypes.sizeof(s),left,aa,n)
        if result<0: raise RuntimeError("C++ rejected joint action")
        cpp.match.changes_left=list(left)
        self.assertEqual(bool(result),cpp.terminal)
    def compare(self,n,random_actions):
        py=fixture(n); cpp=py.clone()
        rng=random.Random(100+n)
        frames=0
        while not py.terminal:
            actions=[{"move":rng.uniform(-1,1),"turn":rng.uniform(-1,1),"fire":rng.choice([True,False])}
                     if random_actions else {} for _ in range(n)]
            if py.tick==0:
                for i,a in enumerate(actions):a["tankType"]=load().TYPE_NAMES_ORDER[i]
            py.advance(actions); self.advance(cpp,actions)
            self.assertEqual(py.native_state_bytes(),cpp.native_state_bytes(),
                             f"{n} players tick {py.tick}")
            frames+=1
        self.assertGreater(frames,15)
        self.assertEqual(py.scores()[0],cpp.scores()[0])
    def test_idle_full_games(self):
        for n in (2,4,6):self.compare(n,False)
    def test_random_full_games(self):
        for n in (2,4,6):self.compare(n,True)
    def test_invalid_is_atomic(self):
        cpp=fixture(2);before=cpp.native_state_bytes()
        s=cpp.match.S;left=(ctypes.c_int*2)(1,1)
        aa=(Action*2)(Action(2,0,0,-1),Action(0,0,0,-1))
        self.assertEqual(self.lib.katatank_advance(ctypes.byref(s),ctypes.sizeof(s),left,aa,2),-1)
        self.assertEqual(before,cpp.native_state_bytes())

if __name__=="__main__":unittest.main()
