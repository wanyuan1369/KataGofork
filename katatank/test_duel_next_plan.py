import hashlib,json,tempfile,unittest
from pathlib import Path
from katatank.duel_next_plan import plan,once,basis
from katatank.duel_feedback import claim
class NextPlan(unittest.TestCase):
 def setUp(self):
  self.t=tempfile.TemporaryDirectory();self.addCleanup(self.t.cleanup);self.p=Path(self.t.name);self.s=self.p/'queue';self.s.mkdir();self.r=self.p/'new.json';self.c=self.p/'catalog.json'
  issue=dict(scope='dev',state='open',priority=1,module='move',diagnosis='No real window',acceptance='Actual window')
  self.issues={'NO_WINDOW':issue}
  self.rec={'round_id':'x','revision':1,'issues':self.issues,'next':['NO_WINDOW']}
  self.q={'last_round':'x','revision':1,'issues':self.issues,'claims':[],'lease':None}
  self.write(self.s/'receipt-x.json',self.rec);self.write(self.s/'queue.json',self.q);self.b=basis(self.s)[2]
  self.recipe={'issue':'NO_WINDOW','repair':'public-forward-physics-v3','scope':'dev','round_id':'n','expected_basis':self.b};self.catalog()
 def write(self,p,z):p.write_text(json.dumps(z))
 def catalog(self):
  self.write(self.r,self.recipe);self.write(self.c,{'schema':'katatank-reviewed-recipe-catalog-v1','recipes':[{'recipe':self.r.name,'sha256':hashlib.sha256(self.r.read_bytes()).hexdigest(),'change':'new matched test fixture'}]})
 def test_ready_but_plan_alone_no_claim(self):
  self.assertEqual(plan(self.s,self.c)['state'],'ready');self.assertEqual(json.loads((self.s/'queue.json').read_bytes())['claims'],[])
 def test_stale_receipt(self):
  self.recipe['expected_basis']={};self.catalog();self.assertEqual(plan(self.s,self.c)['state'],'needs_new_reviewed_repair')
  with self.assertRaisesRegex(ValueError,'stale recipe basis'):claim(self.s,'NO_WINDOW',scope='dev',repair=self.recipe['repair'],round_id='n',recipe_sha256='0'*64,expected_basis={})
 def test_already_happened(self):
  self.q['claims']=[dict(round_id='n',recipe_sha256='e'*64)];self.write(self.s/'queue.json',self.q);r=plan(self.s,self.c);self.assertEqual(r['state'],'needs_new_reviewed_repair');self.assertEqual(r['skipped'][0]['round'],'n')
 def test_legacy_claim_sans_identity(self):
  self.q['claims']=[dict(issue='NO_WINDOW')];self.write(self.s/'queue.json',self.q);(self.p/'n').mkdir();self.assertEqual(plan(self.s,self.c)['state'],'needs_new_reviewed_repair')
 def test_tampered_recipe(self):
  self.r.write_text('{}');self.assertRaisesRegex(ValueError,'recipe bytes',plan,self.s,self.c)
 def test_only_reviewed_local_path(self):
  c=json.loads(self.c.read_bytes());c['recipes'][0]['recipe']='../x.json';self.write(self.c,c);self.assertRaisesRegex(ValueError,'beside catalog',plan,self.s,self.c)
 def test_active_lease_no_duplicate(self):
  self.q['lease']={'round_id':'n'};self.write(self.s/'queue.json',self.q);self.assertEqual(once(self.s,self.c,run=True)['state'],'already_running')
 def test_issue_not_silently_removed(self):
  self.q['issues']={};self.write(self.s/'queue.json',self.q);self.assertRaisesRegex(ValueError,'issues differ',plan,self.s,self.c)
 def test_executes_at_most_one_with_bound_bytes(self):
  calls=[]
  def runner(recipe,store,*,expected_recipe_sha,expected_basis):
   calls.append(1);self.assertEqual(expected_basis,self.b);self.assertEqual(expected_recipe_sha,hashlib.sha256(self.r.read_bytes()).hexdigest());self.q['claims']=[dict(round_id='n',recipe_sha256=expected_recipe_sha)];self.write(self.s/'queue.json',self.q);return dict(round_id='n')
  r=once(self.s,self.c,run=True,runner=runner);self.assertEqual(calls,[1]);self.assertEqual(r['after']['state'],'needs_new_reviewed_repair')

class WindowContinuation(unittest.TestCase):
 def test_prioritize_timing_not_distance_when_observed(self):
  from katatank.duel_window_continuation import forecast
  self.assertEqual(forecast(16,16,176,0,0),'CREATE_BEFORE_DAMAGE_WINDOW')
  self.assertEqual(forecast(16,16,176,2,0),'INSPECT_EXISTING_WINDOWS')
  self.assertEqual(forecast(16,10,176,0,0),'MORE_EVIDENCE')
  with self.assertRaises(ValueError):forecast(16,17,176,0,0)
 def test_nonstandard_scope_never_masquerades_as_diagnostic(self):
  from katatank.duel_window_continuation import derive
  with self.assertRaisesRegex(ValueError,'different analysis scope'):derive('.',{'round_id':'near'})

class PracticeRepairBacklog(unittest.TestCase):
 def item(self,batch,key,description):
  return dict(id=batch,receipt_sha256='1'*64,manifest_sha256='2'*64,scope='verified bounded practice evidence',may_promote=False,open=[dict(id=key,diagnosis=description,acceptance='An actual distinct matched repair')])
 def test_all_open_diagnoses_retained_without_closing_primary(self):
  from katatank.duel_next_plan import practice_repair_backlog
  b={'receipt_sha256':'3'*64}
  rows=[self.item('R1','NO_FIRE','early observed failure'),self.item('R2','NATIVE_OPPONENT_RESPONSE_COVERAGE','new observed native gap'),self.item('R3','NO_FIRE','later observed failure')]
  x=practice_repair_backlog(rows,b)
  self.assertEqual(x['basis'],b);self.assertEqual(x['source_observations'],3);self.assertEqual(x['open_count'],2)
  self.assertFalse(x['auto_execute']);self.assertFalse(x['closes_main_queue']);self.assertTrue(x['requires_reviewed_recipe'])
  n=next(t for t in x['tasks'] if t['id']=='NO_FIRE');self.assertEqual([v['diagnosis'] for v in n['history']],['early observed failure','later observed failure']);self.assertEqual(n['latest']['batch'],'R3');self.assertEqual(n['state'],'needs_reviewed_repair')
 def test_missing_or_unverified_evidence_never_creates_task(self):
  from katatank.duel_next_plan import practice_repair_backlog
  x=self.item('R1','NO_FIRE','real')
  for y in (dict(x,receipt_sha256='bad'),dict(x,may_promote=True),dict(x,open=[dict(id='NO_FIRE',diagnosis='',acceptance='a')])):
   with self.assertRaises(ValueError):practice_repair_backlog([y],{})
  with self.assertRaises(ValueError):practice_repair_backlog([x,x],{})
 def test_later_observation_without_issue_does_not_close_it(self):
  from katatank.duel_next_plan import practice_repair_backlog
  x=self.item('R1','NO_FIRE','real');y=dict(self.item('R2','NO_FIRE','other'),open=[])
  b=practice_repair_backlog([x,y],{})
  self.assertEqual(b['open_count'],1);self.assertEqual(b['tasks'][0]['latest']['batch'],'R1')
