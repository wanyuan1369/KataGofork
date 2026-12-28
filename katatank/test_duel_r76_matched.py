import json,tempfile,unittest
from pathlib import Path
from katatank.duel_r76_matched_receipt import run,SCHEMA
class Matched(unittest.TestCase):
 def test_wrong_round_basis(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'manifest';p.write_text(json.dumps(dict(schema=SCHEMA,id='other',parent_receipt_sha256='x')))
   with self.assertRaises(ValueError):run(d,p,'x')
 def test_trust_actual_bytes(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'manifest';q=Path(d)/'source';q.write_text('{}');p.write_text(json.dumps(dict(schema=SCHEMA,id='R76WarmupAndSoftPrior',parent_receipt_sha256='x',artifacts=dict(soft_reg=dict(file='source',sha256='0'*64)))))
   with self.assertRaises(ValueError):run(d,p,'x')
