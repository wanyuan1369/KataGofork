import unittest
from katatank.native_arena import NativeArena

def fixture(n):
    # Synthetic test fixture, not a server map.
    m=dict(width=1728,height=1152,walls=[],nodes=[],outline=[
        dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
    spawns=[dict(x=300+i*150,y=300,angle=0) for i in range(n)]
    return NativeArena(m,spawns,["assault"]*n,seed=123)

class NativeTests(unittest.TestCase):
    def test_modes_and_observations(self):
        for n in (2,4,6):
            a=fixture(n)
            obs,cfg=a.observation(0)
            self.assertEqual(len(obs["players"]),n)
            self.assertEqual(cfg["physicsHz"],60)
            self.assertEqual(cfg["decisionHz"],15)
            self.assertEqual(obs["phase"],"preparation")
            a.advance([{}]*n)
            self.assertEqual(a.tick,4)
    def test_clone_and_joint_actions(self):
        a=fixture(4); b=a.clone()
        actions=[dict(tankType="scout",move=1,turn=.25,fire=True)]+[{}]*3
        a.advance(actions); b.advance(actions)
        self.assertEqual(a.native_state_bytes(),b.native_state_bytes())
        c=a.clone();c.advance([{}]*4)
        self.assertEqual(a.tick,4); self.assertEqual(c.tick,8)
    def test_switch_and_movement(self):
        a=fixture(2)
        for _ in range(15):a.advance([dict(tankType="heavy",move=1,fire=True),{}])
        o,_=a.observation(0)
        self.assertEqual(o["self"]["tankType"],"heavy")
        self.assertEqual(o["self"]["x"],300)
        self.assertEqual(o["bullets"],[])
        a.advance([dict(move=1,tankType="scout"),{}])
        self.assertAlmostEqual(a.observation(0)[0]["self"]["x"],306.4)
    def test_invalid_action(self):
        a=fixture(2);a.advance([dict(move=float("nan")),{}])
        self.assertTrue(a.terminal); self.assertEqual(a.scores()[0][1],100)
    def test_terminal_full_games(self):
        for n in (2,4,6):
            a=fixture(n)
            while not a.terminal:a.advance([{}]*n)
            pts,rows=a.scores()
            self.assertEqual(len(rows),n)
            self.assertAlmostEqual(sum(pts.values()),50*n,places=3)
    def test_no_drift_vs_vendor_loop(self):
        # Identical valid joint actions through vendor collect_decisions vs direct adapter.
        for n in (2,4,6):
            a=fixture(n);b=a.clone()
            actions=[dict(move=.2,turn=.4,fire=True)]*n
            b.match.agents=[lambda o,c:dict(move=.2,turn=.4,fire=True)]*n
            from ctypes import byref
            from katatank.referee_build import load
            for _ in range(25):
                if a.terminal:break
                a.advance(actions);b.match.collect_decisions()
                load()._LIB.step_n_frames(byref(b.match.S),4)
                self.assertEqual(a.native_state_bytes(),b.native_state_bytes())
if __name__=="__main__":unittest.main()
