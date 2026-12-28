import unittest
from katatank.duel_round import follow
class NextRound(unittest.TestCase):
 def test_no_shot_not_so_good(self):
    s=dict(games=16,valid=16,own_shots=0,self_hits=0,selfshot_deaths=0,hits_on_opponent=0,WDL={'loss':16})
    ids={z['id'] for z in follow(s,False)};self.assertTrue({'never_fired','real_offense','not_blind'}<=ids)
 def test_no_promotion_from_one_narrow_win(self):
    s=dict(games=2,valid=1,own_shots=1,self_hits=1,hits_on_opponent=1,WDL={'win':1})
    self.assertTrue({'invalid','safety','replicate'}<={z['id'] for z in follow(s,False)})

class ResumePointers(unittest.TestCase):
 def test_current_public_pointer_chain(self):
    from pathlib import Path
    from katatank.duel_resume_evidence import verify
    z=verify(Path(__file__).resolve().parents[1]);self.assertGreaterEqual(len(z['chain']),7);self.assertFalse(z['private_verified'])
 def test_reject_stale_resume_pointer_even_with_untampered_chain(self):
    from pathlib import Path
    import tempfile,shutil,json
    from katatank.duel_resume_evidence import verify
    src=Path(__file__).resolve().parents[1]/'katatank'
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)/'katatank';shutil.copytree(src/'rounds',d/'rounds');q=json.loads((src/'PROGRESS.json').read_bytes());q['duel_2p']['next_round_protocol']['revision']-=1;(d/'PROGRESS.json').write_text(json.dumps(q))
        with self.assertRaisesRegex(ValueError,'stale PROGRESS'):verify(t)
 def test_reject_counterfeit_history(self):
    from pathlib import Path
    import tempfile,shutil
    from katatank.duel_resume_evidence import verify
    src=Path(__file__).resolve().parents[1]/'katatank'
    with tempfile.TemporaryDirectory() as t:
        d=Path(t)/'katatank';shutil.copytree(src/'rounds',d/'rounds');shutil.copy(src/'PROGRESS.json',d/'PROGRESS.json');p=d/'rounds/R49.json';p.write_bytes(p.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'round bytes differ'):verify(t)
