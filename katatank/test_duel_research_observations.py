import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from katatank.duel_course_review import actions
from katatank.duel_research_observations import enroll,current
def arm(**k):
 d={p:0 for p in ('windows','requests','shots','hits','self_hits','second_hit_games')};d.update(k);return d
class Review(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name);self.p=self.root/'manifest.json';self.p.write_text('{}')
 def tearDown(self):self.t.cleanup()
 def obj(self,root,mf,parent):
  m=json.loads(mf.read_bytes());return dict(batch=m.get('id','A'),scope='generated',parent=parent,open=[{'id':'MOTION_REGRESSION'}],facts={},may_promote=False)
 def test_zero_windows_and_existing_are_not_the_same(self):
  s={k:arm() for k in ('teacher','sequence','pvt','forced-type-pvt')};s['teacher']=arm(second_hit_games=4);s['pvt']=arm(windows=5);s['forced-type-pvt']=arm(windows=12);self.assertEqual([x['id'] for x in actions(s)],['SEQUENCE_TRANSFER','ELIGIBLE_POLICY_FIRE','MOTION_REGRESSION','PREPARATION_NOT_SUFFICIENT'])
 def test_win_not_certified_by_empty_failures(self):
  s={k:arm(windows=3,requests=2,hits=2,second_hit_games=1) for k in ('teacher','sequence','pvt','forced-type-pvt')};self.assertEqual([x['id'] for x in actions(s)],['NEED_NATIVE_TEST'])
 def test_ownhit_reject(self):
  s={k:arm(self_hits=1) for k in ('teacher','sequence','pvt','forced-type-pvt')};self.assertIn('SELF_HIT_REGRESSION',[x['id'] for x in actions(s)])
 def test_enrollment_recovery_and_idempotence(self):
  with patch('katatank.duel_research_observations.derive',side_effect=self.obj):
   e=enroll(self.root,self.p,'p');self.assertEqual(e,enroll(self.root,self.p,'p'));self.assertEqual(len(current(self.root,'p')),1);self.assertEqual(current(self.root,'other'),[])
   (self.root/'research-observations/index.json').unlink()
   self.assertEqual(e,enroll(self.root,self.p,'p'));self.assertEqual(len(current(self.root,'p')),1)
 def test_altered_input_rejected(self):
  with patch('katatank.duel_research_observations.derive',side_effect=self.obj):
   enroll(self.root,self.p,'p');self.p.write_text('{ }')
   with self.assertRaisesRegex(ValueError,'changed'):current(self.root,'p')
   with self.assertRaisesRegex(ValueError,'reused'):enroll(self.root,self.p,'p')
 def test_altered_receipt_rejected(self):
  with patch('katatank.duel_research_observations.derive',side_effect=self.obj):
   z=enroll(self.root,self.p,'p');(self.root/'research-observations'/z['file']).write_text('{}')
   with self.assertRaisesRegex(ValueError,'changed'):current(self.root,'p')
