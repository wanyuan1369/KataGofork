import tempfile,hashlib,unittest
from pathlib import Path
from katatank.duel_all_round_evidence import resolve,row_refs
class HistoryTests(unittest.TestCase):
 def test_wrong_current_not_accepted_and_exact_archived_is(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);b=b'original';h=hashlib.sha256(b).hexdigest();(p/'index.json').write_bytes(b'new')
   with self.assertRaises(ValueError):resolve(p,'index.json',h,{})
   (p/'history-blobs').mkdir();(p/'history-blobs'/h).write_bytes(b'not original')
   with self.assertRaises(ValueError):resolve(p,'index.json',h,{})
   (p/'history-blobs'/h).write_bytes(b);self.assertEqual(resolve(p,'index.json',h,{}),'archived')
 def test_legacy_untrusted_names(self):
  for n in ('../escape','/x','a\\b','a/../b'):
   with self.assertRaises(ValueError):row_refs('R48',dict(evidence={'s':dict(file=n,sha256='a'*64)}))
 def test_missing_or_malformed_hash_fails(self):
  for z in ({},{'x':'bad'}):
   with self.assertRaises(ValueError):row_refs('R51',dict(evidence_sha256=z))
