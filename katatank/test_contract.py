import unittest
from katatank.contract import legal_actions, public_state

def obs(n=2, phase="battle"):
    me = dict(id=0, alive=True, tankType="assault", canChangeTankType=True,
              tankTypeChangesRemaining=1)
    return dict(tick=0, time=0, phase=phase, dt=1/15, self=me,
                players=[me]+[dict(id=i, alive=True) for i in range(1,n)],
                bullets=[], map={}, zone={}, rules={}, capacityPickup={})

class TestContract(unittest.TestCase):
    def test_all_modes(self):
        for n in (2,4,6):
            actions = legal_actions(obs(n))
            self.assertEqual(len(actions),30)
            self.assertTrue(all(-1 <= a["move"] <= 1 and -1 <= a["turn"] <= 1
                                and type(a["fire"]) is bool for a in actions))
    def test_preparation(self):
        o=obs(6,"preparation")
        self.assertEqual(len(legal_actions(o)),6)
        o["self"]["tankTypeChangesRemaining"]=0
        self.assertEqual(legal_actions(o),({},))
    def test_dead(self):
        o=obs(); o["self"]["alive"]=False
        self.assertEqual(legal_actions(o),())
    def test_unknown_phase(self):
        with self.assertRaises(ValueError): legal_actions(obs(2,"unknown"))
    def test_missing_fields(self):
        o=obs(); del o["bullets"]
        with self.assertRaises(ValueError): public_state(o)
    def test_copy(self):
        o=obs(); s=public_state(o); s["self"]["alive"]=False
        self.assertTrue(o["self"]["alive"])

if __name__ == "__main__": unittest.main()
