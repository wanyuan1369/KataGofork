import copy,unittest
from katatank.duel_r78_stored_aug_receipt import validate_loader_metadata
class R78Loader(unittest.TestCase):
 def data(self):
  rows=[dict(mode=k,index=i,rows=15 if i<7 else 14,actual_source_receipt='a',mirror_registration_receipt='b') for k in ('guide','control') for i in range(8)]
  d=dict(actual_loader_replay_rows=238,actual_reflected_loader_rows=238,rejected_wrong_manifest_and_fake_mirror_receipt=True,source_receipt='a',mirrored_registration='b',real_original_loader_output_sha='c',registered_manifest='d',checks=rows)
  return d
 def test_real_distinct_receipts(self):
  validate_loader_metadata(self.data(),'a','b','c','d')
 def test_catalog_is_not_original_source(self):
  d=self.data();d['source_receipt']='d'
  with self.assertRaises(ValueError):validate_loader_metadata(d,'a','b','c','d')
 def test_one_tape_wrong_receipt(self):
  d=self.data();d['checks'][0]['mirror_registration_receipt']='q'
  with self.assertRaises(ValueError):validate_loader_metadata(d,'a','b','c','d')
 def test_no_replay_rows(self):
  d=self.data();d['actual_loader_replay_rows']=0
  with self.assertRaises(ValueError):validate_loader_metadata(d,'a','b','c','d')
 def test_duplicate_tape(self):
  d=self.data();d['checks'][1]=copy.copy(d['checks'][0])
  with self.assertRaises(ValueError):validate_loader_metadata(d,'a','b','c','d')
 def test_failed_negative_control(self):
  d=self.data();d['rejected_wrong_manifest_and_fake_mirror_receipt']=False
  with self.assertRaises(ValueError):validate_loader_metadata(d,'a','b','c','d')
