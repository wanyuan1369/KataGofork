import copy,unittest
from katatank.staged_manifest_review import prepare,fill,FILE,BASE
class ExplicitManifest(unittest.TestCase):
 def setUp(self):
  self.obj={'mode':'100644','type':'blob','oid':'f'*40};self.new={**self.obj,'oid':'c'*40}
  self.base={'python/train.py':self.obj};self.tip={**self.base,FILE:self.obj,'katatank/existing.py':self.obj}
  self.old={FILE:{'status':'A','reason':'self','reference':'manifest'},'katatank/existing.py':{'status':'A','reason':'existing reason','reference':'prior reference','object':self.obj}}
  self.stage={**self.tip,'katatank/test_case.py':self.new,'katatank/existing.py':self.new}
  self.d=prepare(self.base,self.tip,self.stage,self.old)
  self.r=dict(schema='katatank-explicit-staged-review-v1',original=BASE,parent='a'*40,entries={k:dict(object=v,reason='original regression fixture for '+k,reference='explicit reviewed source '+k) for k,v in self.d.items()})
 def test_review_exact_objects_and_preserve_prior(self):
  doc=fill(self.old,self.d,self.r,'a'*40);self.assertEqual(doc['katatank/existing.py']['previous_reviews'][0]['object'],self.obj);self.assertEqual(doc['katatank/test_case.py']['object'],self.new)
 def test_wrong_hash(self):
  self.r['entries']['katatank/test_case.py']['object']=self.obj
  with self.assertRaises(ValueError):fill(self.old,self.d,self.r,'a'*40)
 def test_missing_declaration(self):
  self.r['entries'].pop('katatank/existing.py')
  with self.assertRaises(ValueError):fill(self.old,self.d,self.r,'a'*40)
 def test_no_auto_text(self):
  self.r['entries']['katatank/test_case.py']['reason']=''
  with self.assertRaises(ValueError):fill(self.old,self.d,self.r,'a'*40)
 def test_modified_original_or_deleted(self):
  for z in ({**self.stage,'python/train.py':self.new},{k:v for k,v in self.stage.items() if k!='katatank/existing.py'}):
   with self.assertRaises(ValueError):prepare(self.base,self.tip,z,self.old)
 def test_bypass_existing_manifest(self):
  with self.assertRaises(ValueError):prepare(self.base,self.tip,{**self.stage,FILE:self.new},self.old)
 def test_unsafe_stage(self):
  for k in ('outside','katatank/../f.py','katatank/audit.py'):
   with self.assertRaises(ValueError):prepare(self.base,self.tip,{**self.stage,k:self.new},self.old)

 def test_exact_frozen_agents_restore_only(self):
  from katatank.staged_manifest_review import FROZEN_AGENTS
  f={'mode':'100644','type':'blob','oid':FROZEN_AGENTS}
  tip=dict(self.tip,**{'AGENTS.md':self.obj});old=dict(self.old,**{'AGENTS.md':{'status':'A','reason':'prior explicit added reason','reference':'prior source','object':self.obj}})
  stage=dict(self.stage,**{'AGENTS.md':f});self.assertEqual(prepare(self.base,tip,stage,old)['AGENTS.md'],f)
  # Arbitrary changed root instructions or adding a nonexisting AGENTS remain prohibited.
  with self.assertRaises(ValueError):prepare(self.base,tip,dict(self.stage,**{'AGENTS.md':self.new}),old)
  with self.assertRaises(ValueError):prepare(self.base,self.tip,dict(self.stage,**{'AGENTS.md':f}),self.old)
