"""Pure synthetic controls: no games, no torch model load, no shared queue."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from katatank.duel_learning_binding import *
from katatank.duel_learning_preflight import verify_reports
from katatank.duel_feedback import REPAIR_ISSUES
class Learning(unittest.TestCase):
 def fixture(self):
  def r(mode):
   return dict(mode=mode,source=dict(commit=TRAIN_COMMIT,tree=TRAIN_TREE,dirty=False,fire_profile=FIRE),initial_weight_bytes_sha256=INIT,model_sha256=WEIGHTS[mode],steps=720,preflight_all_current_public_masks_and_joint_counts_verified=True,head_before={'policy_head':'a','value_head':'b'},head_after={'policy_head':mode,'value_head':mode},actual_sampling_root=[[0]],actual_sampling_own=[] if mode=='root-only' else [[1]]*720,selected_true_root_courses=['x'],root_rows=239,root_window_rows=94,root_early_rows=31,aux_train_rows=463,aux_holdout_rows=233)
  return [r(m) for m in MODES]
 def test_controlled_ablation(self):
  a,b=self.fixture();verify_reports(a,b)
  for k,v in [('actual_sampling_root',[[1]]),('initial_weight_bytes_sha256','wrong'),('steps',0),('head_before',{'policy_head':'x','value_head':'b'}),('actual_sampling_own',[])]:
   z=copy.deepcopy(b);z[k]=v
   with self.subTest(k=k),self.assertRaises(ValueError):verify_reports(a,z)
 def test_archive_derivative_never_replaces_source(self):
  raw=dict(source={'commit':ARCHIVE_COMMIT,'tree':ARCHIVE_TREE,'dirty':False,'fire_profile':FIRE},model_sha256=WEIGHTS['root-only'],feature_schema=FEATURE,prep_profile='fixed-scout',training_profile=FIRE,profile_ablation=False,outcome='loss',tape_file_sha256='a'*64,trace_sha256='b'*64)
  audit=dict(commit='new');r=archive_row(raw,'root-only',audit)
  self.assertEqual(r['source'],raw['source']);self.assertEqual(r['audit_source'],audit);self.assertTrue(r['archive_ingest']);self.assertNotIn('policy_binding',raw)
  self.assertEqual(r['archive_original_sha256'],ARCHIVE_SHA['root-only'])
  self.assertNotEqual(r['policy_binding'],binding(WEIGHTS['root-only'],dict(raw['source'],commit='new'),'root-only'))
  with self.assertRaises(ValueError):archive_row(raw,'root-plus-own',audit)
 def test_recipe_is_exact_issue(self):self.assertEqual(REPAIR_ISSUES[LEARNING_REPAIR],'NN_ONLY_FIRE')
