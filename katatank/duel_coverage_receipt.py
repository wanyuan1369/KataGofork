"""Admit fixed-budget own-course experiment, never a new ordinary Baby win."""
import json,math,collections,re
from pathlib import Path
from katatank.duel_course_review import need,H,inside,read
from katatank.duel_bridge_receipt import i64_vector,is_fire
SCHEMA='katatank-effective-policy-coverage-v1'
def effective(z,labels,reg):
 rows=z['steps'];need(len(rows)==reg['steps'] and z['arm'] in ('uniform','stratified'),'different budget');fire={i for i,q in enumerate(labels) if is_fire(q)};need(sorted(fire)==z['fire_rows'],'false fire labels');counter=collections.Counter()
 for t,r in enumerate(rows):
  ix=r['indices'];need(r['step']==t and len(ix)==reg['batch'] and all(0<=i<len(labels) for i in ix) and r['samples']==z['initial_samples']+(t+1)*reg['batch'],'wrong actual steps');counter.update(ix);n=sum(i in fire for i in ix);need(n==r['fire'] and (z['arm']!='stratified' or n==2),'wrong dosing')
 need(set(counter)==set(range(len(labels))) and dict(counter)=={int(i):v for i,v in z['sample_counts'].items()} and counter.total()==z['total_samples'] and sum(counter[i] for i in fire)==z['fire_samples'],'not full coverage')
 need(z['resume']['raw_model'] and z['resume']['swa_model'] and z['resume']['optimizer'] and z['resume']['samples']==rows[-1]['samples'],'checkpoint resume');return dict(steps=len(rows),rows=len(counter),presentations=counter.total(),fire_presentations=z['fire_samples'],fire_row_exposures=[counter[i] for i in sorted(fire)],teacher_action_matches=sum(a==b for a,b in zip(z['after']['actions'],labels,strict=True)))
def strict(r):
 peak=r['decision_ms']['max'];need(math.isfinite(peak) and r['valid']==(not r['timeout_ticks']) and r['valid']==(peak<=100),'deadline mislabeled');return r['valid']
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'basis');ff={}
 for k,v in m['artifacts'].items():
  p=inside(root,v['file']);need(H(p.read_bytes())==v['sha256'],'altered '+k);ff[k]=p
 reg=read(ff['reg']);frozen=read(ff['frozen']);rep=read(ff['report']);summ=read(ff['summary']);maps=read(ff['maps']);labels=i64_vector(ff['data'],5);old=read(ff['old']);need(not reg['source']['dirty'] and rep['source']==summ['source']==reg['source'] and rep['frozen_sha']==H(ff['frozen'].read_bytes())==summ['frozen_sha'] and rep['registration_sha']==H(ff['reg'].read_bytes())==summ['registration_sha'] and H(ff['report'].read_bytes())==summ['report_sha'],'registry')
 need(reg['steps']==96 and reg['batch']==8 and reg['course_sha']==H(ff['data'].read_bytes()) and old['train']+old['holdout'] and set(reg['new_map_sha']).isdisjoint(old['train']+old['holdout']) and len(reg['new_map_sha'])==3 and reg['new_map_sha']==[x['map_sha256'] for x in maps] and H(ff['maps'].read_bytes())==reg['new_map_file_sha'],'maps or protocol')
 fits={};fitdocs={}
 for arm in ('uniform','stratified'):
  z=read(ff[arm+'_report']);fitdocs[arm]=z;need(z['source']==reg['source'] and z['arm']==arm and z['registration_sha']==rep['registration_sha'] and H(ff[arm+'_report'].read_bytes())==frozen[arm]['report_sha'] and H(ff[arm+'_weights'].read_bytes())==frozen[arm]['sha']==z['checkpoint_sha'],'weights');fits[arm]=effective(z,labels,reg)
 need(fitdocs['uniform']['before']==fitdocs['stratified']['before'] and fitdocs['uniform']['initial_optimizer_digest']==fitdocs['stratified']['initial_optimizer_digest'] and fitdocs['uniform']['lrs']==fitdocs['stratified']['lrs'],'initial state mismatched')
 totals={};keys={};studies={};score=collections.Counter()
 for z in rep['facts']:
  a=z['arm'];i=z['index'];s=z['seat'];k=(i,s);need(z['map']==reg['new_map_sha'][i] and a in ('base-a','base-a-repeat','uniform','stratified') and z['source_model_sha']==(frozen[a]['sha'] if a in frozen else reg['base_sha']),'role or weight')
  d=keys.setdefault(a,{});need(k not in d,'duplicate map/seat');d[k]=z;prefix=ff['report'].parent/(a+'-'+str(i)+'-'+str(s));t=prefix.with_name(prefix.name+'-tape.json');f=prefix.with_name(prefix.name+'-funnel.json');need(H(t.read_bytes())==z['tape_sha'] and H(f.read_bytes())==z['funnel_sha'],'stale tapes')
  c=totals.setdefault(a,collections.Counter());c['scheduled']+=1
  if strict(z):
   c['valid']+=1;c['wins']+=z['score']==100.;c['losses']+=z['score']==0.;c.update({q:z[q] for q in ('shots','hits','self_hits','pre_enemy_certified')})
  else:c['invalid']+=1
 expected={(i,s) for i in range(3) for s in (0,1)};need(all(set(v)==expected for v in keys.values()) and len(keys)==4,'incomplete')
 same=lambda a,b,k:keys[a][k]['tape_sha']==keys[b][k]['tape_sha'] and keys[a][k]['terminal']==keys[b][k]['terminal']
 for a,c in totals.items():h=summ['arms'][a];need(c['valid']==h['valid'] and c['wins']==h['WDL']['W'] and c['losses']==h['WDL']['L'] and c['shots']==h['shots'],'summary')
 eq=dict(base_aa=sum(same('base-a','base-a-repeat',k) for k in expected),candidate_pair=sum(same('uniform','stratified',k) for k in expected),baseline_losses_unchanged=sum(same('base-a-repeat','stratified',k) and keys['base-a-repeat'][k]['score']==0 for k in expected))
 return dict(schema='katatank-effective-coverage-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(fits=fits,own_holdout={a:dict(c) for a,c in totals.items()},paired=eq),scope='Pre-registered own responsive bridge games, local timings. Not ordinary native Baby, not an official resource test. Match repeated-base strict games separately.',may_promote=False,open=[dict(id='SEARCH_OR_STATE_DEPENDENT_POLICY',diagnosis='Same initial network, optimizer and 96 steps. Repeating four true fire labels twelve times more did not change any held-out trajectory between trained arms, or turn any of the five old losses into a win.',acceptance='Measure genuinely state-dependent movement signals and protected early windows; test original P/V/TD search from source-forked training positions and a separate full-game validation. Keep membership and training facts independent from forceful claims of strength.')])
