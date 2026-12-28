import json,tempfile,unittest
from pathlib import Path
from katatank.duel_r74_matched_receipt import run,SCHEMA
class Matched(unittest.TestCase):
 def test_unregistered_basis(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'manifest';p.write_text(json.dumps(dict(schema=SCHEMA,id='old',parent_receipt_sha256='wrong')))
   with self.assertRaises(ValueError):run(d,p,'right')
 def test_changed_source_artifact(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'manifest';q=Path(d)/'fit.json';q.write_text('{}')
   p.write_text(json.dumps(dict(schema=SCHEMA,id='R74UnitAndReach',parent_receipt_sha256='parent',artifacts=dict(unit_reg=dict(file=q.name,sha256='0'*64)))))
   with self.assertRaises(ValueError):run(d,p,'parent')
