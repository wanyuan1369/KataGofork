import unittest
from types import SimpleNamespace
from katatank import course92_row_commitment as course
from katatank.registered_course import binding,source_metadata,exact_source
from katatank.registered_mechanics import environment_contract
class Registry(unittest.TestCase):
 def test_fixed_two_archives_and_sample_dose(self):
  j=course.registry();self.assertEqual(len(j['games']),40);self.assertEqual(sum(len(g['rows']) for g in j['games']),857)
  self.assertEqual(len(j['schedule']),2040)
  for i,rows in j['schedule']:
   self.assertEqual(len(rows),8);self.assertTrue(all(0<=r<len(j['games'][i]['rows']) for r in rows))
  self.assertEqual(sum(len(rows) for i,rows in j['schedule']),16320)
  self.assertEqual(len({(i,r) for i,rows in j['schedule'] for r in rows}),857)
 def test_exact_source(self):
  schema='katatank-r92-two-source-conditional-course16-pvt-v1';m,s=binding(schema)
  self.assertIs(m,course);self.assertTrue(exact_source({'schema':schema,'source':s},schema))
  self.assertFalse(exact_source({'schema':schema,'source':'simultaneous_marginal_search'},schema))
  for k in ('course_archive','course_root_tick','course_root_sha'):
   self.assertTrue(source_metadata({k:None}))
class Environment(unittest.TestCase):
 def fake(self):
  t=SimpleNamespace(model=object(),swa_model=SimpleNamespace(n_averaged=1),optimizer=object(),state={'global_step_samples':104,'swa_sample_accum':8},batch_size=8,swa_period=96,lookahead=object(),swa_update=object())
  t.env=dict(raw_model=t.model,swa_model=t.swa_model,optimizer=t.optimizer,train_state=t.state,batch_size=8,world_size=1,swa_period_samples=96,swa_scale=8.,lookahead_k=6,lookahead_alpha=.5,use_muon=False,use_adamw=False,input_wd_factor=1.,normal_wd_factor=1.,normal_attn_wd_factor=1.,noreg_lr_factor=1.,head_lr_factor=.5,muon_adam_lr_factor=1.,lookahead_counter=1,update_and_return_lr_and_wd=object(),get_effective_lr_scale=object(),schedule_update=object())
  return t
 def test_environment_refs_and_original_relations(self):
  t=self.fake();self.assertEqual(len(environment_contract(t)),5)
  for key,value in [('swa_scale',1.),('swa_period_samples',8),('batch_size',4),('lookahead_counter',2),('raw_model',object())]:
   t=self.fake();t.env[key]=value
   with self.assertRaises(ValueError):environment_contract(t)
  t=self.fake();t.swa_model.n_averaged=2
  with self.assertRaises(ValueError):environment_contract(t)
