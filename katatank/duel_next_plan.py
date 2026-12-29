"""One bounded continuation from a hash-bound receipt and local reviewed recipes.
Never create code, submit to a site, guess an absent recipe or loop a failure.
"""
import argparse,hashlib,json,re
from pathlib import Path
from katatank.duel_feedback import meta,locked,atomic,REPAIR_ISSUES
def H(b):return hashlib.sha256(b).hexdigest()
def basis(store):
 with locked(store) as s:
  q=meta(s);rid=q.get('last_round')
  if not isinstance(rid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',rid):raise ValueError('an actual finalized round is required')
  raw=(s/('receipt-'+rid+'.json')).read_bytes();last=json.loads(raw)
  if last.get('round_id')!=rid or last.get('revision')!=q['revision']:raise ValueError('round identity mismatch')
  review=q.get('review');review_sha=None
  if review:
   name=review['file']
   if Path(name).name!=name or not name.startswith('review-'+rid+'-'):raise ValueError('invalid review filename')
   content=(s/name).read_bytes();review_sha=H(content);z=json.loads(content)
   if review_sha!=review['sha256'] or z['receipt_sha256']!=H(raw) or z['round_id']!=rid or z['revision']!=q['revision']:raise ValueError('invalid review receipt')
  else:z=last
  if z['issues']!=q['issues']:raise ValueError('queue issues differ from immutable facts')
  avail=sorted((k for k,v in q['issues'].items() if v['state'] in ('open','unknown')),key=lambda k:(q['issues'][k]['priority'],k))
  if set(avail)!=set(z['next']) or len(avail)!=len(z['next']):raise ValueError('queue open list mismatch')
  return q,avail,dict(parent=rid,revision=q['revision'],receipt_sha256=H(raw),review_sha256=review_sha)
def practice_repair_backlog(observed,context):
 """Derive actionable reviewed-repair requests from verified side evidence.

 Receipt observations are explicitly nonpromoting. Their open issues cannot
 close an accepted main-queue task or authorize a new command. Preserve every
 earlier diagnosis even when a newer one changes the concrete acceptance.
 """
 tasks={};batches=set()
 for item in observed:
  batch=item.get('id');receipt=item.get('receipt_sha256');manifest=item.get('manifest_sha256')
  if not isinstance(batch,str) or not re.fullmatch('[A-Za-z0-9-]{1,50}',batch) or batch in batches or item.get('may_promote') is not False:
   raise ValueError('unbound or duplicate nonpromoting observation')
  if not all(isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x) for x in (receipt,manifest)):
   raise ValueError('nonpromoting repair requires exact observation evidence hashes')
  batches.add(batch);issues=set()
  for row in item['open']:
   key=row.get('id')
   if not isinstance(key,str) or not re.fullmatch('[A-Z][A-Z0-9_]{1,100}',key) or key in issues or set(row)!={'id','diagnosis','acceptance'}:
    raise ValueError('invalid/doubled nonpromoting open issue')
   if not all(isinstance(row[k],str) and row[k].strip() for k in ('diagnosis','acceptance')):
    raise ValueError('nonpromoting issue missing concrete diagnosis or acceptance')
   issues.add(key)
   ev=dict(batch=batch,receipt_sha256=receipt,manifest_sha256=manifest,scope=item['scope'],diagnosis=row['diagnosis'],acceptance=row['acceptance'])
   entry=tasks.setdefault(key,dict(id=key,state='needs_reviewed_repair',may_promote=False,history=[]))
   entry['history'].append(ev)
   entry['latest']=ev
 # Stable ordered IDs for human/agent review, not an inferred execution priority.
 # Main queue/recipe runners remain separately authorized; none of these is an
 # executable recipe only because a diagnostic produced it.
 return dict(schema='katatank-practice-repair-backlog-v1',basis=context,source_observations=len(observed),open_count=len(tasks),tasks=[tasks[k] for k in sorted(tasks)],auto_execute=False,requires_reviewed_recipe=True,closes_main_queue=False)

def plan(store,catalog):
 cp=Path(catalog).resolve();c=json.loads(cp.read_bytes());root=cp.parent
 if c.get('schema')!='katatank-reviewed-recipe-catalog-v1' or not isinstance(c.get('recipes'),list):raise ValueError('unreviewed catalog format')
 q,open_ids,context=basis(store);picked=[];skipped=[];seen=set()
 if q.get('lease'):return dict(schema='katatank-next-plan-v1',state='already_running',basis=context,active=q['lease']['round_id'],new_games=0)
 for entry in c['recipes']:
  name=entry['recipe'];rp=(root/name).resolve()
  if Path(name).is_absolute() or rp.parent!=root or rp.suffix!='.json':raise ValueError('recipe must be an exact file beside catalog')
  data=rp.read_bytes();d=H(data)
  if d!=entry['sha256'] or not re.fullmatch('[0-9a-f]{64}',d) or d in seen:raise ValueError('duplicate or unverified recipe bytes')
  seen.add(d);r=json.loads(data);rid=r.get('round_id');issue=r.get('issue');repair=r.get('repair')
  if not isinstance(rid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',rid) or repair not in ('timing-physics-v1','public-forward-physics-v3','per-decision-public-cert-cache-v2','subcell-root-own-transfer-v1') or REPAIR_ISSUES.get(repair)!=issue:raise ValueError('unreviewed issue-to-repair mapping')
  def skip(why):skipped.append(dict(round=rid,issue=issue,reason=why))
  if any(x.get('round_id')==rid or x.get('recipe_sha256')==d for x in q['claims']) or (root/rid).exists():skip('previously claimed or output already exists');continue
  if issue not in open_ids:skip('issue not open');continue
  if r.get('scope')!=q['issues'][issue]['scope']:raise ValueError('recipe scope mismatch')
  if r.get('expected_basis')!=context:skip('not pre-registered against this receipt/review');continue
  # The allowed runner revalidates actual input hashes, stage artifacts and
  # lock under the same receipt. Never accept commands or entry points here.
  if not isinstance(entry.get('change'),str) or not entry['change'].strip():raise ValueError('specify what is genuinely different before running again')
  picked.append((q['issues'][issue]['priority'],rid,dict(recipe=name,sha256=d,round=rid,issue=issue,repair=repair,change=entry['change'])))
 picked.sort(key=lambda x:(x[0],x[1]))
 tasks=[dict(id=i,state=q['issues'][i]['state'],module=q['issues'][i]['module'],acceptance=q['issues'][i]['acceptance'],diagnosis=q['issues'][i]['diagnosis']) for i in open_ids]
 result=dict(schema='katatank-next-plan-v1',basis=context,state='ready' if picked else 'needs_new_reviewed_repair' if tasks else 'no_open_tasks',first=picked[0][-1] if picked else None,tasks=tasks,skipped=skipped,new_games=0)
 # Bind this specific archived diagnostic to the exact finalized manifest. A
 # later unrelated dataset never inherits its conclusions or queues code.
 if context['parent']=='S7Q4':
  try:
   from katatank.duel_window_continuation import derive
   raw=(root/'S7Q4-manifest.json').read_bytes();receipt=json.loads((Path(store)/'receipt-S7Q4.json').read_bytes())
   if H(raw)!=receipt['manifest_sha256'] or H((Path(store)/'receipt-S7Q4.json').read_bytes())!=context['receipt_sha256']:raise ValueError('receipt/diagnosis mismatch')
   result['verified_scope_diagnosis']=diag=derive(root,json.loads(raw))
   for task in result['tasks']:
    if task['id'] in diag['addresses']:task['experiment_to_run_next']=diag['next_action']
   from katatank.duel_counterfire_continuation import derive as read_counterfactual,PARENT
   if context['receipt_sha256']==PARENT:
    extra=read_counterfactual(root,PARENT);result['counterfactual_diagnosis']=extra
    for task in result['tasks']:
     if task['id'] in ('SELF_HIT','NO_FIRE','NO_WINDOW','NN_ONLY_FIRE'):
      task['additional_verified_repair_requirements']=extra['next']

  except (OSError,KeyError,ValueError,TypeError) as error:
   result.update(state='needs_verified_diagnosis',first=None,diagnostic_blocker=str(error))
 if (root/'research-observations/index.json').exists() or context['receipt_sha256']=='557eedf5e6eaf56dde18b19591613d39dd211f557a6c21baf3d0a1f1370e64aa':
  try:
   from katatank.duel_research_observations import current
   observed=current(root,context['receipt_sha256'])
   if context['receipt_sha256']=='557eedf5e6eaf56dde18b19591613d39dd211f557a6c21baf3d0a1f1370e64aa' and not observed:raise ValueError('missing reviewed development receipt')
   result['nonpromoting_practice_observations']=observed
   result['research_repair_backlog']=practice_repair_backlog(observed,context)
   for task in result['tasks']:
    if task['id'] in ('NO_FIRE','NO_WINDOW','NN_ONLY_FIRE','NATIVE_WINS'):
     task['practice_requirements']=[dict(batch=x['id'],receipt_sha256=x['receipt_sha256'],open=[u['id'] for u in x['open']]) for x in observed]
  except (OSError,KeyError,ValueError,TypeError) as error:result.update(state='needs_verified_diagnosis',first=None,practice_blocker=str(error))
 return result

def once(store,catalog,*,run=False,runner=None):
 step=plan(store,catalog)
 if not run or step['state']!='ready':return step
 path=Path(catalog).resolve().parent/step['first']['recipe']
 if H(path.read_bytes())!=step['first']['sha256']:raise ValueError('recipe was replaced')
 if runner is None:
  from katatank.duel_cycle import execute as runner
 receipt=runner(path,store,expected_recipe_sha=step['first']['sha256'],expected_basis=step['basis'])
 # A new recipe cannot auto-register itself. Stop after exactly one batch,
 # evaluate the fresh receipt, and expose missing repairs instead of rerunning.
 return dict(schema='katatank-one-cycle-v1',started=step['first'],receipt_round=receipt['round_id'],after=plan(store,catalog))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--store',required=True);p.add_argument('--catalog',required=True);p.add_argument('--out');p.add_argument('--execute-one',action='store_true');a=p.parse_args()
 z=once(a.store,a.catalog,run=a.execute_one)
 if a.out:
  dest=Path(a.out)
  if dest.exists():raise ValueError('refuse to overwrite prior plan')
  atomic(dest,z)
 print(json.dumps(z,ensure_ascii=False,indent=2))
