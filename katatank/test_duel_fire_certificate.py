import copy,math,unittest
from itertools import product
from katatank.native_arena import NativeArena
from katatank.duel_safe_fire import contact,allowed
class PublicCertificate(unittest.TestCase):
    def test_every_release_frame_and_discrete_response_on_fixture(self):
        m=dict(width=1728,height=1152,outline=[{'x':x,'y':y} for x,y in ((0,0),(1728,0),(1728,1152),(0,1152))],walls=[],nodes=[])
        a=NativeArena(m,[dict(x=300,y=300,angle=0),dict(x=344,y=300,angle=0)],['scout','scout'],seed=1)
        for _ in range(15):a.advance([{},{}])
        o,c=a.observation(0);self.assertTrue(contact(o,c))
        self.assertFalse(allowed(dict(move=1,fire=True),True));self.assertTrue(allowed(dict(move=0,turn=0,fire=True),True))
        for delay,mv,turn,enemyfire in product(range(4),(-1,0,1),(-1,0,1),(False,True)):
            b=a.clone();s=b.match.S;s.tanks[0].cooldown=delay
            before=s.tanks[0].hp;enemyhp=s.tanks[1].hp
            b.advance([dict(fire=True),dict(move=mv,turn=turn,fire=enemyfire)])
            self.assertEqual(s.tanks[0].inFlight,0);self.assertLess(s.tanks[1].hp,enemyhp)
            self.assertEqual(s.tanks[0].hp,before)
        for alter in ('wall','close','far','ownbullet','late','unknown'):
            z=copy.deepcopy(o);cfg=dict(c)
            if alter=='wall':z['map']['walls'].append(dict(x1=327,y1=260,x2=327,y2=350))
            if alter=='close':z['players'][1]['x']=331
            if alter=='far':z['players'][1]['x']=420
            if alter=='ownbullet':z['bullets'].append({'ownerId':z['self']['id']})
            if alter=='late':z['tick']=1201
            if alter=='unknown':cfg['physicsHz']=59
            with self.subTest(case=alter):self.assertFalse(contact(z,cfg))
