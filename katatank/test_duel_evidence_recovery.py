import tempfile,json,unittest
from pathlib import Path
from katatank.duel_evidence_recovery import *
class Recovery(unittest.TestCase):
 def test_wrong_basis(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'manifest.json';p.write_text(json.dumps(dict(schema=SCHEMA,id='R72MissingOriginals',parent_receipt_sha256='x')))
   with self.assertRaises(ValueError):run(d,p,'x')
 def test_hash_mismatch(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'manifest.json';q=Path(d)/'witness.json';q.write_text('{}');p.write_text(json.dumps(dict(schema=SCHEMA,id='R72MissingOriginals',parent_receipt_sha256=PARENT,artifacts=dict(witness=dict(file=q.name,sha256='0'*64)))))
   with self.assertRaises(ValueError):run(d,p,PARENT)
