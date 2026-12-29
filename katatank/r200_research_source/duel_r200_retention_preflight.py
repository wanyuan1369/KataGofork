"""R200 preregistered causal retention order, no new training/geometry/tapes."""
from pathlib import Path
import json,hashlib,copy
import numpy as np
from types import SimpleNamespace
from katatank.duel_r197_writer import canonical,sha,need,original_shuffle,window_size,source_check
from katatank.duel_r197_learner import Corpus,npz
from katatank.nn_features import ACTIONS
BASE=Path(__file__).resolve().parents[2];OUT=BASE/'r200-retention-preflight';OLD=BASE/'r197-g1-learner'
def read(p):return json.loads(p.read_text())
a0=read(BASE/'r197-g1-learner-admission.json');plan=read(OLD/'plan.json');report=read(OLD/'report.json')
need(sha(BASE/'r197-g1-learner-admission.json')=='fd750c0101851d8e3c8c7a53168fa69d07d0c1ddcd790fe29049bd84eac36c29','prior authorization')
need(sha(OLD/'plan.json')=='04849b128cffb7608949f943773bc33acee5e05ff65f0513f0f515b0e0757c46' and sha(OLD/'report.json')=='61eccac5729d64dd6d922111a972b8b5a2491e9555b4006daff40724849598d7','prior actual experiment')
need(sha(BASE/a0['parent_checkpoint'])=='c8faa1a9d7c359a38c6e40147189da1d9e17d375df38a3dda82007f723b9a883','same actual P1 file')
files=[];all_ids=set();data={};membership={};full_writer_refs=[];writers={}
for gen,approved in enumerate(a0['generations']):
 path=BASE/approved['manifest'];need(sha(path)==approved['manifest_sha'] and sha(BASE/approved['independent_review'])==approved['review_sha'],'original independently approved files')
 m=read(path);need(len(m['games'])==12 and m['all_natural'],'full natural files')
 for item in m['games']:
  game=item['game_key'];key=f'{gen}:{game}';f=OLD/f'writer-{gen}-{game}.json';writers[key]=sha(f)
  need(writers[key]==report['binding']['writers'][key] and item['receipt_sha']==approved['approved_receipts'][game],'original writer receipt binding')
  w=read(f);need(w['source_receipt']==item['receipt_sha'],'true receipt')
  folder=BASE/item['path'];need(sha(folder/'learner.npz')==item['learner_sha'],'actual training data exact')
  rows=npz(folder/'learner.npz');data[key]=rows;rr=w['records'];need(len(rr)==len(rows['row_id']),'all rows')
  for x in rr:
   j=x['row'];rid=str(rows['row_id'][j]);need(x['row_id']==rid and rid not in all_ids,'unique actual original row');all_ids.add(rid)
  byrow=sorted(rr,key=lambda z:z['row']);need([x['row'] for x in byrow]==list(range(len(rr))),'complete row numbers')
  refs=[(key,j,rep) for j,x in enumerate(byrow) for rep in range(x['copy_count'])]
  files.append(dict(key=key,generation=gen,writer_sha=writers[key],copies=len(refs),refs=refs))
need(len(files)==24 and len(all_ids)==10024 and sum(x['copies'] for x in files)==2492,'fixed actual written corpus')
refs=[ref for f in reversed(files) for ref in f['refs']]
oldrefs=[];target=window_size(len(refs))
for f in reversed(files):
 oldrefs.extend(f['refs'])
 if len(oldrefs)>=target:break
def perm(source,seed=197321):
 ix=original_shuffle(seed,np.arange(len(source)),len(source));independent=np.random.RandomState(seed).permutation(len(source))
 need(np.array_equal(ix,independent),'independent original permutation')
 return [source[i] for i in ix]
oldorder=perm(oldrefs);need(target==611 and len(oldorder)==616 and oldorder==[tuple(x) for x in plan['whole_window_order']] and oldorder[:576]==[tuple(x) for x in plan['order']],'reconstruct actual P2 order negative control')
neworder=perm(refs);sel=neworder[:576];need(len(set(sel))==576,'unique copy order')
fire=np.asarray([bool(a.get('fire',False)) for a in ACTIONS])
def stats(order):
 unique={(k,str(data[k]['row_id'][j])) for k,j,c in order}
 s=dict(copies=len(order),unique=len(unique),cheap=0,fire_legal_rows=0,fire_visit_rows=0,fire_visits=0,fire_target_rows=0,fire_chosen_rows=0,fire_target_mass=0.)
 for k,j,c in order:
  d=data[k];v=d['search_visits'][j,fire];t=d['target_int16'][j,fire]
  s['cheap']+=int(d['cheap'][j]);s['fire_legal_rows']+=int(d['legal'][j,fire].any());s['fire_visit_rows']+=int(v.sum()>0);s['fire_visits']+=int(v.sum());s['fire_target_rows']+=int(t.sum()>0);s['fire_chosen_rows']+=int(fire[d['chosen'][j]]);s['fire_target_mass']+=float(d['target_normalized'][j,fire].sum())
 return s
def strata(x):return dict(all=stats(x),g0=stats([a for a in x if a[0].startswith('0:')]),g1=stats([a for a in x if a[0].startswith('1:')]),g0_3_raw_0=stats([a for a in x if a[0]=='0:g0-3-raw-0']))
summary=dict(scope='R200 retention only prereg; NO TRAINING, NO GAME, no label changes',source=source_check()['head'],old_code='17810267bb82dec0c580d4af6b5eda0dda47989f',old_admission_sha=sha(BASE/'r197-g1-learner-admission.json'),old_report_sha=sha(OLD/'report.json'),old_plan_sha=sha(OLD/'plan.json'),parent_sha=a0['parent_sha'],all_writers=writers,original_target=611,original_whole_window=616,retention_target=2492,actual_retention_window=len(neworder),fixed_dose=576,shuffle_seed=197321,old_baseline_reconstructed=True,original_selected=strata(oldorder[:576]),all_written=strata(refs),candidate_selected=strata(sel),overlap_p2_copies=len(set(sel)&set(oldorder[:576])),full_order=[list(x) for x in neworder],selected_order=[list(x) for x in sel],selected_order_sha=hashlib.sha256(canonical(sel)).hexdigest())
neg=[]
def reject(name,fn):
 try:fn()
 except ValueError as e:neg.append(dict(case=name,error=str(e)))
 else:raise AssertionError(name)
reject('old admission does not authorize R200',lambda:Corpus(BASE,BASE/'r197-g1-learner-admission.json',sha(BASE/'r197-g1-learner-admission.json'),OUT,None,None))
# Run actual schedule control on known immutable metrics, no TrainerStep or optimizer.
base_stats=dict(new_copies=1193,written_copies=2492,all_writers=writers,unique_written=2492)
old00=read(BASE/'r197-g0-learner/report.json')['binding'];state={'tank_r197_binding':old00,'global_step_samples':672}
def fake(order):
 c=object.__new__(Corpus);c.gen=1;c.oldreport=report;c.preflight=summary;c.full_stats=copy.deepcopy(base_stats);c.order=list(order);c.all_window_order=list(order);c.files=files;c.rows={k:(v,None) for k,v in data.items()};c.expected='preflight-not-authorized';return c
ok=fake(neworder).schedule(SimpleNamespace(state=state))
need(ok['planned_samples']==576 and ok['remaining_credit']==960,'actual schedule preserves fixed credit/dose')
wrong=list(neworder);wrong[0],wrong[1]=wrong[1],wrong[0]
reject('wrong permutation',lambda:fake(wrong).schedule(SimpleNamespace(state=state)))
reject('wrong shuffle seed',lambda:fake(perm(refs,197322)).schedule(SimpleNamespace(state=state)))
badstate=copy.deepcopy(state);badstate['tank_r197_binding']['remaining_credit']=911
reject('wrong inherited credit',lambda:fake(neworder).schedule(SimpleNamespace(state=badstate)))
bad=fake(neworder);bad.oldreport=copy.deepcopy(report);bad.oldreport['binding']['planned_samples']=624
reject('changed actual P2 dose',lambda:bad.schedule(SimpleNamespace(state=state)))
summary['negative_controls']=neg;summary['schedule_preflight']=ok
(OUT/'report.json').write_bytes(canonical(summary))
print(json.dumps({k:v for k,v in summary.items() if k not in ('full_order','selected_order','all_writers','schedule_preflight')},indent=2))
