"""Only public arithmetic/provenance tests; never pretend to run private games in CI."""
import copy,json,unittest
from pathlib import Path
from katatank.duel_r203_public_contract import validate,validate_source
ROOT=Path(__file__).resolve().parents[1]
class R203PublicCheckpoint(unittest.TestCase):
    def setUp(self): self.doc=json.loads((ROOT/'katatank/rounds/R203.json').read_bytes())
    def test_actual_sanitized_contract(self): self.assertTrue(validate(self.doc));self.assertTrue(validate_source(ROOT))
    def reject(self,path,value):
        q=copy.deepcopy(self.doc);d=q
        for k in path[:-1]: d=d[k]
        d[path[-1]]=value
        with self.assertRaises(ValueError): validate(q)
    def test_no_raw_win_as_clean(self): self.reject(['r203_facts','by_mode','guide','clean_active'],8)
    def test_partial_not_full(self): self.reject(['r203_facts','games'],40)
    def test_no_false_win_gate(self): self.reject(['r203_facts','teacher_status'],'PASS')
    def test_no_writer_authorized(self): self.reject(['r203_facts','writer_executed'],True)
    def test_exact_threshold(self): self.reject(['r203_facts','fixed_teacher_thresholds','net_extra_clean_active'],3)
    def test_history_gap_not_verified(self): self.reject(['r202_recovery','full_historical_private_verified'],True)
    def test_no_native_Baby_claim(self): self.reject(['r203_facts','new_Baby_games'],1)
    def test_feedback_cannot_train(self): self.reject(['automatic_feedback','optimizer_authorized'],True)
