import copy,unittest
from katatank.duel_ledger import check,summarize
from katatank.baby7_worker import FILE_SHA,ELF_SHA
class TestPairedVerdict(unittest.TestCase):
    def rows(self):
        base=dict(outcome='loss',scores=[0,100],seat=0,model_sha256='a'*64,map_sha256='b'*64,invalid=None,calls=[2,2],peak_ms=[5.,10.],tick=7,opponent=dict(file=FILE_SHA,library=ELF_SHA,native=True,clock=True,budget_ms=15.),native_fallback_frames=0,trace_sha256='d'*64)
        return [base,dict(base,seat=1,scores=[100,0])]
    def test_both_seats(self):
        r=check(self.rows(),'a'*64);self.assertEqual(summarize(r,r)['candidate']['loss'],2)
    def test_fail_closed(self):
        for update in [dict(native_fallback_frames=1),dict(calls=[1,1]),dict(peak_ms=[5,101]),dict(scores=[100,0]),dict(outcome='win'),dict(model_sha256='e'*64),dict(seat=1)]:
            z=copy.deepcopy(self.rows());z[0].update(update)
            with self.subTest(update=update),self.assertRaises(ValueError):check(z,'a'*64)
        with self.assertRaises(ValueError):check(self.rows()[:1],'a'*64)
        with self.assertRaises(ValueError):check(self.rows(),'a'*64,{'b'*64})
    def test_invalid_not_win(self):
        z=self.rows();z[0].update(outcome='invalid',invalid={'reason':'deadline'})
        r=check(z,'a'*64);self.assertEqual(summarize(r,r)['candidate']['invalid'],1)
