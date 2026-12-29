"""Independent R200 frozen source review and no-optimizer schedule checks."""
import ast,subprocess,hashlib,json,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from katatank.duel_r197_writer import ROOT,sha,source_check,canonical
from katatank.duel_r197_learner import Corpus,npz
B=ROOT.parent;D=B/'r200-retention-independent-source-audit';P=B/'r200-retention-preflight';O=B/'r197-g1-learner'
def rd(p):return json.loads(Path(p).read_text())
def git(*x):return subprocess.check_output(['git','-C',str(ROOT),*x],text=True)
old='17810267bb82dec0c580d4af6b5eda0dda47989f';new='f395066e7aaa1671db270dcac34c8c5316f964cc'
assert git('rev-parse','HEAD').strip()==new and git('rev-parse','HEAD^{tree}').strip()=='8d53d9571675b747df2a24fd4abd141368db53da' and not git('status','--porcelain')
names=git('diff','--name-status',old,new).splitlines();assert names==['M\tkatatank/duel_r197_learner.py','A\tkatatank/duel_r200_retention_preflight.py']
p='katatank/duel_r197_learner.py';before=git('show',old+':'+p);after=git('show',new+':'+p)
assert (ROOT/p).read_text()==after
def nodes(t):
 out={}
 for n in ast.parse(t).body:
  if isinstance(n,ast.ClassDef):
   for m in n.body:
    if isinstance(m,ast.FunctionDef):out[n.name+'.'+m.name]=ast.dump(m,include_attributes=False)
  elif isinstance(n,ast.FunctionDef):out[n.name]=ast.dump(n,include_attributes=False)
 return out
a,b=nodes(before),nodes(after);assert a.keys()==b.keys();changed=sorted(k for k in a if a[k]!=b[k]);assert changed==['Corpus.__init__','Corpus.schedule','fit']
# Fit's only changed AST term is the explanatory plan scope string; actual loop/checkpoint identical.
def fit_normalized(t):
 f=next(x for x in ast.parse(t).body if isinstance(x,ast.FunctionDef) and x.name=='fit')
 for k in ast.walk(f):
  if isinstance(k,ast.keyword) and k.arg=='scope':k.value=ast.Constant(value='metadata-only')
 return ast.dump(f,include_attributes=False)
assert fit_normalized(before)==fit_normalized(after)
paths=['katatank/duel_r197_writer.py','katatank/trainer_step.py','katatank/checkpoint.py','katatank/registered_mechanics.py','katatank/td_targets.py','katatank/policy_target_schema.py','katatank/nn_model.py','python/train.py','python/shuffle.py','python/katago/train/metrics_pytorch.py','cpp/program/play.cpp','cpp/search/searchresults.cpp','cpp/core/rand.cpp','cpp/dataio/trainingwrite.cpp']
pins={}
for p in paths:
 oid=git('rev-parse',old+':'+p).strip();assert git('rev-parse',new+':'+p).strip()==oid and git('hash-object',p).strip()==oid;pins[p]=oid
source=source_check();assert source['head']==new
prod=rd(P/'report.json');template=rd(P/'admission-template.json');prior=rd(B/'r197-g1-learner-admission.json');report=rd(O/'report.json');plan=rd(O/'plan.json');ind=rd(B/'r197-retention-independent-preflight/report.json');orders=rd(B/'r197-retention-independent-preflight/orders.json')
assert sha(P/'report.json')=='f4df1b6ef564870dc09f8d73671945c92bd06f7c4d3f41c8812b666d93235c93' and prod['source']==new
assert prod['selected_order']==orders['full'] and prod['selected_order_sha']==ind['full']['order_sha'] and hashlib.sha256(canonical(prod['full_order'])).hexdigest()==ind['full']['window_sha'] and plan['order']==orders['old']
assert prod['old_code']==old and prod['old_admission_sha']==sha(B/'r197-g1-learner-admission.json') and prod['old_report_sha']==sha(O/'report.json') and prod['old_plan_sha']==sha(O/'plan.json') and prod['parent_sha']==sha(B/prior['parent_checkpoint'])
assert template['approved'] is False and template['scope']=='R200-all-written-retention-ab-v1' and template['learner_source']==new and template['generation']==1 and template['parent_sha']==prior['parent_sha'] and template['parent_checkpoint']==prior['parent_checkpoint'] and template['generations']==prior['generations'] and template['retention_preflight_sha']==sha(P/'report.json') and template['retention_preflight']=='r200-retention-preflight/report.json'
assert template['independent_writer_verdict_sha']==sha(B/'r197-writer-independent-audit/verdict.json') and sha(B/template['previous_learner_report'])==template['previous_learner_report_sha'] and sha(B/template['previous_learner_independent'])==template['previous_learner_independent_sha']
g1audit=rd(B/'r197-g1-learner-independent-audit/report.json');assert g1audit['status']=='PASS_FIXED_G1_COMPLETE_24_ACTUAL_CLI_EXTERNAL_ADMISSION' and g1audit['admission_sha']==prod['old_admission_sha'] and g1audit['actual_checkpoint']['candidate_sha']==report['candidate_sha']
files=[];rows={};writers={};refs=[]
for gen,auth in enumerate(template['generations']):
 m=rd(B/auth['manifest']);rv=rd(B/auth['independent_review']);assert sha(B/auth['manifest'])==auth['manifest_sha']==rv['manifest_sha'] and sha(B/auth['independent_review'])==auth['review_sha'] and rv['independent_pass'] and auth['independent_pass'] and m['all_natural'] and len(m['games'])==12 and auth['approved_receipts']==rv['approved_receipts']=={i['game_key']:i['receipt_sha'] for i in m['games']}
 for item in m['games']:
  key=f'{gen}:{item["game_key"]}';p=O/('writer-'+key.replace(':','-')+'.json');w=rd(p);writers[key]=sha(p);assert writers[key]==prod['all_writers'][key]==report['binding']['writers'][key] and w['source_receipt']==item['receipt_sha'];f=B/item['path'];assert sha(f/'receipt.json')==item['receipt_sha'] and sha(f/'learner.npz')==item['learner_sha'] and sha(f/'td.npy')==item['td_sha']
  with np.load(f/'learner.npz',allow_pickle=False) as z:ids=z['row_id'].copy()
  rows[key]=({'row_id':ids},None);recs=sorted(w['records'],key=lambda q:q['row']);assert [q['row_id'] for q in recs]==ids.tolist()
  rr=[(key,q['row'],c) for q in recs for c in range(q['copy_count'])];files.append(dict(key=key,generation=gen,writer_sha=writers[key],copies=len(rr),refs=rr))
  if gen==0:assert p.read_bytes()==(B/'r197-g0-learner'/p.name).read_bytes()
assert len(files)==24 and sum(f['copies'] for f in files)==2492
# Plain dry schedule only, no TrainerStep or optimizer object.
state={'tank_r197_binding':rd(B/'r197-g0-learner/report.json')['binding'],'global_step_samples':672}
full=[tuple(x) for x in prod['full_order']]
def fake(order):
 c=object.__new__(Corpus);c.gen=1;c.oldreport=report;c.preflight=prod;c.full_stats=dict(new_copies=1193,written_copies=2492,all_writers=writers,unique_written=2492);c.order=list(order);c.all_window_order=list(order);c.files=files;c.rows=rows;c.expected='preflight-only-no-approval';return c
ok=fake(full).schedule(SimpleNamespace(state=copy.deepcopy(state)));assert ok['planned_samples']==576 and ok['remaining_credit']==960 and ok['order_sha']==prod['selected_order_sha']
neg=[]
def reject(n,fn):
 try:fn()
 except ValueError as e:neg.append(dict(case=n,error=str(e)))
 else:raise AssertionError(n)
reject('old admission',lambda:Corpus(B,B/'r197-g1-learner-admission.json',sha(B/'r197-g1-learner-admission.json'),D,None,None))
reject('unapproved template',lambda:Corpus(B,P/'admission-template.json',sha(P/'admission-template.json'),D,None,None))
wrong=list(full);wrong[0],wrong[1]=wrong[1],wrong[0];reject('wrong order',lambda:fake(wrong).schedule(SimpleNamespace(state=state)))
refs=[r for f in reversed(files) for r in f['refs']];per=np.random.RandomState(197322).permutation(len(refs));reject('wrong seed',lambda:fake([refs[i] for i in per]).schedule(SimpleNamespace(state=state)))
bad=copy.deepcopy(state);bad['tank_r197_binding']['remaining_credit']=911;reject('wrong credit',lambda:fake(full).schedule(SimpleNamespace(state=bad)))
c=fake(full);c.oldreport=copy.deepcopy(report);c.oldreport['binding']['planned_samples']=624;reject('changed dose',lambda:c.schedule(SimpleNamespace(state=state)))
# Full static diff retained, independent scope limited to trusted external authorization.
(D/'source.diff').write_text(git('diff',old,new))
v=dict(status='PASS_FIXED_SINGLE_VARIABLE_RETENTION_READY_FOR_EXTERNAL_APPROVAL',source=source,tree=git('rev-parse','HEAD^{tree}').strip(),changed_files=names,changed_functions=changed,fit_ast_equal_except_plan_scope=True,unchanged_pins=pins,unchanged_functions=sorted(k for k in a if k not in changed),production_preflight_sha=sha(P/'report.json'),unapproved_template_sha=sha(P/'admission-template.json'),independent_coverage_sha=sha(B/'r197-retention-independent-preflight/report.json'),g1_actual_independent_sha=sha(B/'r197-g1-learner-independent-audit/report.json'),original_g1_admission_sha=sha(B/'r197-g1-learner-admission.json'),same_parent_sha=sha(B/prior['parent_checkpoint']),all24_writer_bytes=writers,selected_order_sha=ok['order_sha'],full_window_sha=hashlib.sha256(canonical(full)).hexdigest(),fixed_samples=576,fixed_steps=72,credit_after=960,negative_controls=neg,scope='No optimizer, no training, no held geometry. Actual writer/TD/label verification, batch, loss and inherited optimizer remain original; only expanded all-written window and fixed same dose, guard and plan metadata. Template remains false; parent must issue new external exact SHA with independent verdict binding. Existing public TOKEN/self-signed-process trust boundary persists, not arbitrary tamper proof.')
(D/'verdict.json').write_text(json.dumps(v,indent=2));print('PASS',sha(D/'verdict.json'),flush=True)
