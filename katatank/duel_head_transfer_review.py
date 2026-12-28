"""Typed, nonpromoting diagnostic-head receipt. Rebuilds data and metrics
from course/fit indices and actual predictions produced by a clean tensor reload.
A receipt can open a followup, never substitute for new complete games.
"""
import json,re,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,inside,need
from katatank.duel_optimizer_feature_review import array
from katatank.contract import BATTLE_ACTIONS
SCHEMA='katatank-original-head-reset-diagnostic-v1'
def asfire(n):
 need(isinstance(n,int) and 7<=n<7+len(BATTLE_ACTIONS),'noncombat label');return BATTLE_ACTIONS[n-7][2]
def counts(y,act):
 need(len(y)==len(act) and len(y)>0,'missing predictions')
 return dict(rows=len(y),correct=sum(a==b for a,b in zip(y,act)),fire_rows=sum(asfire(a) for a in y),fire_correct=sum(a==b and asfire(a) for a,b in zip(y,act)))
def fixed_gate(stat):
 return stat['rows']==6 and stat['correct']>=5 and stat['fire_rows']==stat['fire_correct']==2
def run(root,manifest,parent):
 m=read(manifest);need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch(r'[A-Za-z0-9-]{1,50}',m['id']),'basis')
 keys={'checkpoint','course','fit','registration','raw','recheck'}|{k+'_'+f for k in ('preserve','reset') for f in ('weights','steps','report')}
 need(set(m['artifacts'])==keys,'artifact set');p={k:inside(root,z['file']) for k,z in m['artifacts'].items()}
 for k,v in p.items():need(H(v.read_bytes())==m['artifacts'][k]['sha256'],'altered '+k)
 R=read(p['raw']);v=read(p['recheck']);reg=read(p['registration']);fit=read(p['fit'])
 need(v['schema']=='katatank-replayed-original-head-reset-v1' and v['source']['dirty'] is False and R['source']==reg['source'] and R['source']['dirty'] is False,'unclean source')
 need(v['checkpoint_sha']==reg['base_sha']==H(p['checkpoint'].read_bytes()) and v['fit_report_sha']==H(p['fit'].read_bytes()) and v['training_course_sha']==fit['course_data_sha']==reg['course_data_sha']==H(p['course'].read_bytes()) and v['reset_report_sha']==H(p['raw'].read_bytes()) and v['registration_sha']==R['registration_sha']==H(p['registration'].read_bytes()),'identity')
 need(not v['may_promote'] and not v['games'] and not v['holdout_accessed'],'invalid scope')
 with zipfile.ZipFile(p['course']) as z:orig=array(z,'5','q','<i8');seat=array(z,'8','q','<i8');tick=array(z,'9','q','<i8');leg=array(z,'2','?','|b1')
 chosen=fit['selected_rows'];need(len(set(chosen))==len(chosen)==122 and set(chosen)==set(range(len(orig))),'chosen rows');fields={'fixed':reg['fixed_rows'][:6],'train':reg['train_rows'],'inner':reg['inner_rows']};need(len(set(fields['fixed']))==6 and set(fields['fixed'])<=set(fields['train']) and len(fields['train'])==len(fields['inner'])==61 and not(set(fields['train'])&set(fields['inner'])) and set(fields['train']+fields['inner'])==set(range(122)),'split mismatch')
 facts={}
 for k in ('preserve','reset'):
  q=v['arms'][k];raw=read(p[k+'_report']);need(raw==R['arms'][k] and raw['model_fingerprint']==q['fingerprint'] and q['weight_sha']==raw['weight_sha']==H(p[k+'_weights'].read_bytes()) and q['unchanged_nonpolicy_tensors']==38 and all(n.startswith('policy_head.') for n in q['changed_policy_tensors']) and raw['frozen_tensors_exact'],'unexpected parameter changes')
  steps=[json.loads(line) for line in p[k+'_steps'].read_bytes().splitlines()];need(len(steps)==reg['steps_fixed']==raw['steps']==96 and all(s['row_indices']==reg['fixed_rows'] for s in steps),'attempted extra phase')
  metrics={}
  for field,ids in fields.items():
   a=q['splits'][field];r=raw['after'][field];ji=[chosen[i] for i in ids];y=[orig[i] for i in ji];ac=a['predicted'];s=counts(y,ac)
   need(a['targets']==y==r['targets'] and ac==r['predicted'] and all(0<=act<len(leg[i]) and leg[i][act] and leg[i][t] for i,act,t in zip(ji,ac,y)),'wrong actions or illegal')
   need(all(key[1:]==[seat[i],tick[i]] for key,i in zip(a['keys'],ji)) and s=={k:a[k] for k in s} and s['correct']==r['correct'] and s['fire_correct']==r['fire_correct'] and a['rank']==r['matrix_rank'],'row metrics')
   metrics[field]=dict(**s,rank=a['rank'])
  passed=fixed_gate(metrics['fixed']);need(passed==raw['fixed_gate_pass'] and not passed,'not a rejected fixed run');facts[k]=dict(steps=len(steps),verified_frozen_tensors=q['unchanged_nonpolicy_tensors'],changed_policy_tensors=len(q['changed_policy_tensors']),metrics=metrics)
 action=dict(id='RESPONSIVE_POLICY_HEAD_TRANSFER',diagnosis='Moving beyond the collapsed representation changed legal preferences, but the frozen-trunk, single-seed, six-case fixed gate was not met. Diagnostic state_dicts are not resumable policies.',acceptance='Keep all preregistered seeds. Train original full policy/value models with restorable optimizer on whole-map separated actionable and negative examples. Track own-cell channels and action margins; evaluate genuinely new complete games only under the registered gate. Never equate these classroom metrics with ordinary Baby wins.')
 return dict(schema='katatank-head-reset-nonpromotion-v1',batch=m['id'],parent_receipt_sha256=parent,scope='two frozen-trunk diagnostic actors; historical course only; no new games',manifest_sha256=H(Path(manifest).read_bytes()),facts=facts,open=[action],may_promote=False)
