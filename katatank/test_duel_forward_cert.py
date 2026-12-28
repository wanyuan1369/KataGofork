"""Existence and negative controls on original calibrated game, not live matches."""
import copy,unittest
from itertools import product
from katatank.duel_event_oracle import Oracle
from katatank.duel_safe_fire import contact
from katatank.duel_forward_cert import certifier
from katatank.native_arena import NativeArena
class ForwardCertificate(unittest.TestCase):
    def test_new_window_four_delays(self):
        m=dict(width=1728,height=1152,outline=[{'x':x,'y':y} for x,y in ((0,0),(1728,0),(1728,1152),(0,1152))],walls=[],nodes=[])
        a=NativeArena(m,[dict(x=700,y=600,angle=0),dict(x=750,y=600,angle=0)],['scout','heavy'],seed=3)
        for _ in range(15):a.advance([{},{}])
        for tick in (60,1300):
            a.match.S.tick=tick;o,c=a.observation(0);f=certifier(o,c)
            shot={'move':0,'turn':0,'fire':True}
            if tick==1300:self.assertFalse(contact(o,c))
            self.assertTrue(f(shot))
            self.assertTrue(f({'move':0,'turn':.5,'fire':True}))
            for delay,mv,tr in product(range(4),(-1,0,1),(-1,0,1)):
                b=a.clone();s=b.match.S;s.tanks[0].cooldown=delay;b.advance([shot,dict(move=mv,turn=tr,fire=False)])
                for _ in range(3):
                    if b.terminal:break
                    b.advance([{'move':1,'turn':1},dict(move=-mv,turn=-tr)])
                self.assertEqual(s.nextBulletId,1);self.assertEqual(s.tanks[0].inFlight,0);self.assertEqual(s.tanks[0].hp,3);self.assertEqual(s.tanks[1].hp,4)
            wall=copy.deepcopy(o);wall['map']['walls'].append(dict(x1=740,y1=400,x2=740,y2=800));self.assertFalse(certifier(wall,c)(shot))
            far=copy.deepcopy(o);far['players'][1]['x']=900;self.assertFalse(certifier(far,c)(shot))
