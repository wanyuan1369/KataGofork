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

class CurrentEvidenceNegativeControls(unittest.TestCase):
 def test_new_evidence_rejects_wrong_parent_or_changed_artifact(self):
  from katatank.duel_research_observations import derive
  from katatank.duel_r139_receipt import SCHEMA as A
  from katatank.duel_r140_receipt import SCHEMA as B
  from katatank.duel_r141_r146_receipt import SCHEMA as C
  from katatank.duel_r142_receipt import SCHEMA as D
  from katatank.duel_r145_receipt import SCHEMA as E
  from katatank.duel_r149_receipt import SCHEMA as F
  from katatank.duel_r148_r151_receipt import SCHEMA as G
  from katatank.duel_r154_r156_receipt import SCHEMA as H
  from katatank.duel_r157_receipt import SCHEMA as I
  from katatank.duel_r152_upstream_receipt import SCHEMA as J
  from katatank.duel_r158_receipt import SCHEMA as K
  from katatank.duel_r160_receipt import SCHEMA as L
  from katatank.duel_r166_receipt import SCHEMA as M
  from katatank.duel_r167_receipt import SCHEMA as N
  from katatank.duel_r175_receipt import SCHEMA as O
  from katatank.duel_r174_motion_receipt import SCHEMA as P
  from katatank.duel_r174_eval_receipt import SCHEMA as Q
  from katatank.duel_r176_paths_receipt import SCHEMA as R
  from katatank.duel_r175_value_receipt import SCHEMA as S
  from katatank.duel_r178_receipt import SCHEMA as T
  from katatank.duel_r177_receipt import SCHEMA as U
  from katatank.duel_r180_receipt import SCHEMA as V
  from katatank.duel_r182_receipt import SCHEMA as W
  from katatank.duel_r179_ingress_receipt import SCHEMA as X
  from katatank.duel_r181_startup_receipt import SCHEMA as Y
  from katatank.duel_r184_r186_receipt import SCHEMA as Z
  from katatank.duel_r181_course_receipt import SCHEMA as AA
  from katatank.duel_r181_stop_latch_receipt import SCHEMA as BB
  from katatank.duel_r187_r188_receipt import SCHEMA as CC
  from katatank.duel_r191_native_receipt import SCHEMA as DD
  from katatank.duel_r191_rank_r192_prefire_receipt import SCHEMA as EE
  from katatank.duel_r193_wall_short_receipt import SCHEMA as FF
  from katatank.duel_r193_r194_moving_flight_receipt import SCHEMA as GG
  from katatank.duel_r195_suffix_receipt import SCHEMA as HH
  from katatank.duel_r194_evasion_short_receipt import SCHEMA as II
  from katatank.duel_r197_generation_receipt import SCHEMA as JJ
  from katatank.duel_r197_learner_receipt import SCHEMA as KK
  from katatank.duel_r197_second_learner_receipt import SCHEMA as LL
  from katatank.duel_r197_final_strict_receipt import SCHEMA as MM
  from katatank.duel_r200_retention_prereg_receipt import SCHEMA as NN
  from katatank.duel_r200_retention_actual_fit_receipt import SCHEMA as OO
  from katatank.duel_r203_shuffle_restore_receipt import SCHEMA as PP
  from katatank.duel_r200_fixed48_strict_receipt import SCHEMA as QQ
  from katatank.duel_r201_actual_attack_coverage_receipt import SCHEMA as RR
  from katatank.duel_r204_value_calibration_receipt import SCHEMA as SS
  from katatank.duel_r203_course_stage_prereg_receipt import SCHEMA as TT
  from hashlib import sha256
  pairs=((A,'R139RealJointFitAndTransfer'),(B,'R140FiniteSearchCoverage'),(C,'R141R146PhysicsAndFullCourse'),(D,'R142OptInFixedBatchDiagnostics'),(E,'R145ActualTurnDecodeCollapse'),(F,'R149FrozenPolicySampling'),(G,'R148R151ActionResolutionAndFailure'),(H,'R154R156ActualValueEvidence'),(I,'R157RealPairedValueFit'),(J,'R152UpstreamActualShuffleDrift'),(K,'R158ActualThreeModelFailure'),(L,'R160ActualRawResponsiveFullCourse'),(M,'R166ActualRawTerminalContrast'),(N,'R167ActualBothSeatTerminalVFit'),(O,'R175ExactDiagnosticsAndResponseScope'),(P,'R174CorrectOld37Motion'),(Q,'R174ActualThreeModelOrdinaryEvaluation'),(R,'R171R176RealNaturalPathContrasts'),(S,'R175ActualValueDirectionAndPolicyCollapse'),(T,'R178ActualTerminalReturnRootSearch'),(U,'R177ActualAllKeySerialResourceContrast'),(V,'R180ActualHistoricalCallResourceProfile'),(W,'R182StrictLockedTerminalCache'),(X,'R179ActualSourceIngressDuplicateScope'),(Y,'R181ActualStartupIntegrationFailure'),(Z,'R184R186ActualCompletePerformance'),(AA,'R181V3FirstFourActualCourses'),(BB,'R181ActualStoppedAndLatchContrast'),(CC,'R187R188ActualCompositionAndReachReasons'),(DD,'R191ActualNativeOrdinary16'),(EE,'R191RankR192ActualPrefireDiagnosis'),(FF,'R193ActualPublicWallShortContrast'),(GG,'R193R194MovingFlightActualNoCoverage'),(HH,'R195ActualCommittedSuffixFixture'),(II,'R194ActualEvasionShortPVT'),(KK,'R197ActualG0Learner'),(JJ,'R197ActualGeneration0'),(LL,'R197ActualG1Learner'),(MM,'R197ActualFixed24StrictOrdinary'),(NN,'R200RetentionOnlyPreflight'),(OO,'R200ActualRetentionFit'),(PP,'R203OriginalShuffleExcludeRecovery'),(QQ,'R200ActualFixed48RetentionEvaluation'),(RR,'R201ActualTrainingAttackCoverage'),(SS,'R204ActualValueCalibration'),(TT,'R203CourseStagePreregistration'))
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);mf=root/'manifest.json';p=root/'proof.json';p.write_text('changed')
   for schema,key in pairs:
    with self.subTest(schema=schema):
     v=dict(schema=schema,id=key,parent_receipt_sha256='expected',artifacts={'sample':dict(file='proof.json',sha256=sha256(b'original').hexdigest())})
     if schema==JJ:v['generation']=0
     mf.write_text(json.dumps(v))
     with self.assertRaisesRegex(ValueError,'basis'):derive(root,mf,'other')
     with self.assertRaisesRegex(ValueError,'changed sample'):derive(root,mf,'expected')
     v['artifacts']['sample']['file']='../outside.json';mf.write_text(json.dumps(v))
     with self.assertRaises((ValueError,OSError)):derive(root,mf,'expected')
