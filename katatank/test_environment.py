import math
import unittest
from katatank.environment import Arena,Tank,Bullet,scale_at,outside_damage,wall_hit,validate_action

def make(n=2):
    # Synthetic empty map, never asserted to be official.
    m=dict(outline=[(0,0),(1000,0),(1000,1000),(0,1000)],walls=[],shape="square",width=1000,height=1000)
    ps=[Tank(i,100+i*120,100,0,"assault") for i in range(n)]
    return Arena(m,ps)

class EnvironmentTests(unittest.TestCase):
    def test_zone(self):
        for t,s in [(0,1),(1200,1),(5400,math.sqrt(.1)),(6600,math.sqrt(.1)),(7200,0)]:
            self.assertAlmostEqual(scale_at(t),s)
    def test_damage(self):
        self.assertEqual([outside_damage(t) for t in (0,1,60,61,120,121)],[0,1,0,1,0,1])
    def test_prepare(self):
        a=make();x=a.players[0].x
        for _ in range(15):a.step({0:dict(tankType="heavy",move=1,fire=True),1:{}})
        self.assertEqual(a.tick,60);self.assertEqual(a.players[0].x,x)
        self.assertEqual(a.players[0].hp,5);self.assertFalse(a.bullets)
        a.step({0:dict(tankType="scout",move=1),1:{}})
        self.assertEqual(a.players[0].tank_type,"heavy")
        self.assertAlmostEqual(a.players[0].x,x+96/15)
    def test_pickup(self):
        a=make();a.tick=60;a.players[0].pos=a.center
        for _ in range(7):a.step({0:{},1:{}})
        self.assertIsNone(a.claimed)
        a.step({0:{},1:{}})
        self.assertEqual(a.claimed,0);self.assertEqual(a.players[0].capacity,6)
    def test_invalid(self):
        for bad in (dict(move=float("nan")),dict(turn=2),dict(tankType=None),dict(fire=1)):
            with self.assertRaises(ValueError):validate_action(bad)
    def test_bullet_and_reward(self):
        a=make();a.tick=60;a.players[1].hp=1
        a.bullets=[Bullet(0,"assault",(a.players[1].x-23,100),(215,0),age=16)]
        a.step({0:{},1:{}})
        self.assertTrue(a.done);self.assertEqual(a.players[0].hp,4)
        self.assertEqual(a.standings()[0]["score"],100)
    def test_simultaneous(self):
        a=make();a.tick=60
        for p in a.players:p.hp=1
        a.bullets=[Bullet(0,"assault",(197,100),(215,0),age=16),
                   Bullet(1,"assault",(123,100),(-215,0),age=16)]
        a.step({0:{},1:{}})
        self.assertTrue(a.done);self.assertFalse(any(p.alive for p in a.players))
        self.assertEqual(a.standings()[0]["score"],50)
    def test_reflection(self):
        hit=wall_hit((20,10),(-20,0),(0,0),(0,100),5)
        self.assertAlmostEqual(hit[0],.75);self.assertEqual(hit[1],(1.,-0.))
    def test_clone_modes(self):
        for n in (2,4,6):
            a=make(n);b=a.clone();b.step({p.id:{} for p in b.players})
            self.assertEqual(a.tick,0);self.assertEqual(b.tick,4)
            self.assertEqual(len(b.observe(0)["players"]),n)
if __name__=="__main__":unittest.main()
