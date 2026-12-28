import unittest
from katatank.native_arena import NativeArena
from katatank.duel_flight_oracle import full_flight,compiler
class FullFlight(unittest.TestCase):
 def test_self_reflection_rejected(self):
    m=dict(width=1728,height=1152,outline=[{'x':x,'y':y} for x,y in ((0,0),(1728,0),(1728,1152),(0,1152))],walls=[dict(x1=365,y1=180,x2=365,y2=420)],nodes=[])
    a=NativeArena(m,[dict(x=300,y=300,angle=0),dict(x=1400,y=980,angle=0)],['scout','heavy'],seed=321)
    for _ in range(15):a.advance([{},{}])
    o,c=a.observation(0);self.assertFalse(full_flight(o,c)[0])
    # Hard game terminal clears remaining risk even if the projectile is not
    # absorbed; keep anchor explicit, no claim about early-game effectiveness.
    a.match.S.tick=7194;t=a.match.S.tanks[0];t.x=a.match.S.cx;t.y=a.match.S.cy;t.outTicks=0
    aa=a.clone();o,c=aa.observation(0);ok,dur=full_flight(o,c)
    if ok:self.assertLessEqual(dur,6)
 def test_early_long_range_three_ricochet_clearance(self):
    import math
    m=dict(width=1728,height=1152,outline=[{'x':x,'y':y} for x,y in ((0,0),(1728,0),(1728,1152),(0,1152))],walls=[dict(x1=x,y1=120,x2=x,y2=850) for x in (320,400)],nodes=[])
    a=NativeArena(m,[dict(x=360,y=300,angle=math.pi/4),dict(x=1300,y=900,angle=0)],['sniper','heavy'],seed=7)
    for _ in range(15):a.advance([{},{}])
    o,c=a.observation(0);ok,n=full_flight(o,c);self.assertTrue(ok);self.assertLess(n,120);self.assertGreater(n,14)
    for delay in range(4):
        for enemy_move in (-1,1):
            b=a.clone();s=b.match.S;s.tanks[0].cooldown=delay;before=s.tanks[0].hp
            for tick in range(0,n+3,4):b.advance([{'fire':tick==0},{'move':enemy_move,'turn':.5}])
            self.assertEqual(s.nextBulletId,1);self.assertEqual(s.tanks[0].hp,before);self.assertEqual(s.tanks[0].inFlight,0)
