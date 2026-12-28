import unittest
from katatank.live_readonly_audit import refs,workflow_view,verify_report,BASE
class Live(unittest.TestCase):
 def test_distinct_refs(self):self.assertEqual(refs('a'*40+'\trefs/heads/master\n'),{'refs/heads/master':'a'*40})
 def test_bad_ref(self):
  with self.assertRaises(ValueError):refs('a'*40+'\trefs/heads/x\n'+'b'*40+'\trefs/heads/x\n')
 def test_old_ci_never_fresh(self):self.assertEqual(workflow_view('b'*40,{'sha':'a'*40})['state'],'STALE')
 def test_partial_ci_blocks(self):
  x=workflow_view('b'*40,{'sha':'b'*40,'run_id':1,'jobs':[{'name':'evidence-contract','status':'completed','conclusion':'success'}]});self.assertEqual(x['state'],'REPORTED_BLOCKED')
 def test_wrong_comparator_pair(self):
  with self.assertRaises(ValueError):verify_report(dict(official='a'*40,fork='b'*40,port='c'*40,base=BASE),dict(official='f'*40,fork='b'*40,candidate='c'*40))
