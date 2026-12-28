"""Pure fixtures deliberately do not count as native matches."""
import json,tempfile,unittest
from pathlib import Path
from katatank.duel_projection_match_review import H,check_tape,run
class ProjectionReview(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.d=Path(self.tmp.name);self.t=self.d/'tape'
  acts=[{'fire':True},{}];raw=json.dumps([[0,acts]]).encode();self.t.write_bytes(raw)
  self.r=dict(tape_file_sha256=H(raw),outcome='loss',calls=[1,1],tick=4,seat=0,tape_complete=True,terminal_state_sha256='0'*64,trace_sha256=H(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n'))
 def test_valid_request(self):self.assertEqual(check_tape(self.r,self.t),1)
 def test_invalid_prefix_not_complete(self):
  r=dict(self.r,outcome='invalid',invalid={'reason':'deadline'},calls=[2,1],tape_complete=False)
  self.assertEqual(check_tape(r,self.t),1)
  with self.assertRaises(ValueError):check_tape(dict(r,tape_complete=True),self.t)
 def test_tape_hash(self):
  with self.assertRaises(ValueError):check_tape(dict(self.r,tape_file_sha256='1'*64),self.t)
 def test_calls(self):
  with self.assertRaises(ValueError):check_tape(dict(self.r,calls=[0,1]),self.t)
 def test_trace(self):
  with self.assertRaises(ValueError):check_tape(dict(self.r,trace_sha256='1'*64),self.t)
 def test_missing_manifest_artifact(self):
  p=self.d/'m';p.write_text(json.dumps(dict(schema='katatank-projection-match-review-v1',id='fixture',parent_receipt_sha256='x',artifacts={'first-injury':{'file':'missing','sha256':'0'*64}})))
  with self.assertRaises(ValueError):run(self.d,p,'x')
 def test_wrong_parent(self):
  p=self.d/'m';p.write_text(json.dumps(dict(schema='katatank-projection-match-review-v1',id='fixture',parent_receipt_sha256='x',artifacts={})))
  with self.assertRaises(ValueError):run(self.d,p,'y')
