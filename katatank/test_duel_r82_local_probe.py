import unittest
from katatank.duel_r82_local_diagnostic_receipt import objectid
class PinnedBlob(unittest.TestCase):
 def test_git_blob_prefix(self):
  self.assertEqual(objectid(b'hello\n'),'ce013625030ba8dba906f756967f9e9ca394464a')
 def test_change_not_same_original(self):
  self.assertNotEqual(objectid(b'hello\n'),objectid(b'hello'))
