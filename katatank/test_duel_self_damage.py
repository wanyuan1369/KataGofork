"""Synthetic private-referee rule fixture; never evidence of victory."""
import tempfile,unittest
from katatank.duel_event_oracle import Oracle
from katatank.native_arena import NativeArena
class SelfDamage(unittest.TestCase):
    def test_single_shot_wall_and_clear_lane_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            probe=Oracle(tmp)
            for wall in (False,True):
                arena=NativeArena(dict(width=1728,height=1152,outline=[{'x':x,'y':y} for x,y in ((0,0),(1728,0),(1728,1152),(0,1152))],nodes=[],walls=[dict(x1=365,y1=180,x2=365,y2=420)] if wall else []),[dict(x=300,y=300,angle=0),dict(x=900,y=750,angle=0)],['scout','scout'],seed=123)
                initial=arena.match.S.tanks[0].hp;events=[]
                while arena.tick<240 and not arena.terminal:events+=probe.step(arena,[{'fire':arena.tick==60},{}])
                with self.subTest(wall=wall):
                    self.assertEqual(arena.match.S.nextBulletId,1)
                    self.assertEqual(arena.match.S.stormHits[0],0)
                    if wall:
                        self.assertEqual(len(events),1)
                        self.assertEqual((events[0]['projectile_id'],events[0]['owner'],events[0]['victim']),(0,0,0))
                        self.assertGreater(events[0]['bounces_before_damage'],0)
                        self.assertEqual(arena.match.S.tanks[0].hp,initial-1)
                    else:
                        self.assertFalse(events);self.assertEqual(arena.match.S.tanks[0].hp,initial)
