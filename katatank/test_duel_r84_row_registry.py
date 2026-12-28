import collections,unittest
from katatank.course80_row_commitment import registry,REGISTRY_SHA,H
from pathlib import Path
class FrozenProof(unittest.TestCase):
 def test_registry_bytes_pin(self):
  import katatank.course80_row_commitment as m
  self.assertEqual(H(Path(m.__file__).with_name('course80_row_registry.json').read_bytes()),REGISTRY_SHA)
 def test_all_registered_rows_exposed(self):
  r=registry();counts=collections.Counter(i for i,x in r['schedule']);self.assertEqual(counts,{i:85 for i in range(24)})
  self.assertEqual({(i,k) for i,x in r['schedule'] for k in x},{(i,k) for i,g in enumerate(r['games']) for k in range(len(g['rows']))})
  self.assertTrue(all(len(x)==8 for _,x in r['schedule']))
 def test_returned_registry_immutable(self):
  r=registry()
  with self.assertRaises(TypeError):r['games'][0]['label']='x'
  with self.assertRaises(TypeError):r['schedule'][0][1][0]=99
 def test_distinct_labels_and_row_commitments(self):
  r=registry();self.assertEqual(len(set(x['label'] for x in r['games'])),24)
  d=[h for x in r['games'] for h in x['rows']];self.assertEqual(len(d),580);self.assertEqual(len(set(d)),580)
