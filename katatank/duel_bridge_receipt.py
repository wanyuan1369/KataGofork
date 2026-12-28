"""Record actual teacher/student separation without inferring responsive Baby strength."""
from pathlib import Path
import ast,collections,io,json,math,re,struct,zipfile
from katatank.duel_course_review import inside,need,read,H
from katatank.duel_reach_transfer_review import is_fire
SCHEMA='katatank-responsive-own-bridge-course-v1'
def i64_vector(p,key):
 # Only a single exact numeric NPY vector. No Python pickle, numpy import,
 # full tensor deserialization or evaluation in receipt/CI.
 with zipfile.ZipFile(p) as npz:
  nm=str(key)+'.npy';info=npz.getinfo(nm);need(0<info.file_size<2_000_000,'numeric vector size');f=io.BytesIO(npz.read(nm))
 need(f.read(8)==b'\x93NUMPY\x01\x00','NPY header');n=struct.unpack('<H',f.read(2))[0];need(n<=4096,'large header');h=ast.literal_eval(f.read(n).decode().strip())
 need(h['descr']=='<i8' and h['fortran_order'] is False and len(h['shape'])==1,'non-numeric or wrong dtype');b=f.read();need(len(b)==h['shape'][0]*8,'vector length');return list(struct.unpack('<'+'q'*h['shape'][0],b))
def samples(fit,labels):
 rows=fit['selected_rows'];need(rows==list(range(len(labels))) and fit['initial_samples']+sum(len(z['row_indices']) for z in fit['steps'])==fit['final_samples'],'reported update size differs')
 ids=[];count=fit['initial_samples']
 for z in fit['steps']:
  ix=z['row_indices'];count+=len(ix);need(len(ix)==8 and all(isinstance(i,int) and 0<=i<len(labels) for i in ix) and z['samples']==count and math.isfinite(z['loss']) and z['gradient_l2']>0,'wrong sampled training step');ids+=ix
 return dict(steps=len(fit['steps']),presentations=len(ids),different=len(set(ids)),fire_presentations=sum(is_fire(labels[i]) for i in ids))
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch('[A-Za-z0-9-]{1,50}',m['id']),'basis');files={}
 for n,v in m['artifacts'].items():
  p=inside(root,v['file']);need(H(p.read_bytes())==v['sha256'],'changed '+n);files[n]=p
 reg=read(files['reg']);course=read(files['report']);fit=read(files['fit']);ereg=read(files['eval_reg']);ev=read(files['eval']);labels=i64_vector(files['data'],5)
 need(reg['source']==course['source'] and not reg['source']['dirty'] and not fit['source']['dirty'] and fit['source']==ereg['source']==ev['source'] and all(z['fire_profile']=='locked-flight-2p-v3' for z in (fit['source'],course['source'])),'source identity')
 need(H(files['reg'].read_bytes())==fit['registration_sha']==course['registration_sha']==ereg['course_registration_sha'] and H(files['report'].read_bytes())==fit['course_report_sha'] and H(files['data'].read_bytes())==course['course_sha']==fit['course_data_sha'],'lineage')
 need(H(files['model'].read_bytes())==ereg['candidate_sha']==fit['candidate_sha'] and H(files['fit'].read_bytes())==ereg['fit_report_sha'] and reg['base_sha']==ereg['base_sha'] and fit['before']!=fit['after'],'frozen weights')
 train=read(files['train_maps']);hold=read(files['held_maps']);need([r['map_sha256'] for r in train]==reg['train'] and [r['map_sha256'] for r in hold]==reg['holdout']==ereg['holdout'] and set(reg['holdout']).isdisjoint(reg['train']) and H(files['train_maps'].read_bytes())==reg['train_file_sha'] and H(files['held_maps'].read_bytes())==reg['holdout_file_sha'],'split contamination')
 tr=collections.Counter();seen=set();rows=0;st=course['support']
 for z in course['facts']:
  grp=str(z['index'])+'-'+str(z['seat']);f=files['case'+grp];g=read(f);key=g['map'],g['seat'];need(key not in seen and H(f.read_bytes())==z['report_sha'] and g['map']==train[z['index']]['map_sha256'] and g['seat']==z['seat'],'bad source game');seen.add(key)
  for arm in ('baseline','teacher'):
   a=g[arm];tp=f.parent/(arm+'.json');fu=f.parent/(arm+'-funnel.json');need(H(tp.read_bytes())==a['tape_sha'] and H(fu.read_bytes())==a['funnel_sha'],'source tape/funnel')
   tr[arm+'_wins']+=a['score']==100.;tr[arm+'_prewindow']+=a['pre_enemy_certified'];tr[arm+'_self']+=a['self_hits'];tr[arm+'_enemy_self']+=a['enemy_self_hits'];tr[arm+'_hits']+=a['hits']
  if g['positive']:need(g['teacher']['score']>g['baseline']['score'] and g['teacher']['pre_enemy_certified']>g['baseline']['pre_enemy_certified'] and g['teacher']['hits']>g['baseline']['hits'] and g['teacher']['self_hits']==g['teacher']['enemy_self_hits']==0,'bad positive');tr['positive']+=1
  rows+=g['accepted_rows'];tr['fire_labels']+=g['fire_labels'];tr['approach_labels']+=g['prewindow_labels']
 need(len(seen)==len(train)*2 and rows==st['rows']==len(labels) and tr['fire_labels']==sum(map(is_fire,labels))==st['fire_labels'] and tr['approach_labels']==st['movement_labels'] and tr['positive']==st['positive_games'],'labels')
 actual=samples(fit,labels);out={};keys=set();by={r['map_sha256']:r['index'] for r in hold}
 for z in ev['facts']:
  arm=z['arm'];s=z['seat'];geo=z['map'];need(geo in by and arm in ('baseline','candidate') and (arm,geo,s) not in keys,'held evaluation identities');keys.add((arm,geo,s));out.setdefault(arm,collections.Counter());k=out[arm];k['wins']+=z['score']==100.;k['losses']+=z['score']==0.;k['pre_enemy_certified']+=z['pre_enemy_certified'];k['shots']+=z['shots'];k['hits']+=z['hits'];k['self_hits']+=z['self_hits'];k['enemy_hits']+=z['enemy_hits'];p=files['eval'].parent/(arm+'-'+str(by[geo])+'-'+str(s));need(H(p.with_suffix('.json').read_bytes())==z['tape_sha'] and H(p.with_name(p.name+'-funnel.json').read_bytes())==z['funnel_sha'],'held tape/funnel')
 need(len(keys)==len(hold)*4,'incomplete evaluation')
 return dict(schema='katatank-responsive-own-bridge-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(training_maps=len(train),training_games=len(seen)*2,train=dict(tr),update=actual,candidate=ereg['candidate_sha'],held_maps=len(hold),held_games=len(keys),held={k:dict(v) for k,v in out.items()}),scope='New custom bridge maps only; own responsive actor; no held original Baby matchup, deployment timing or official acceptance. Direct executed teacher-action labels, not MCTS visits.',may_promote=False,open=[dict(id='SAMPLED_ACTION_TRANSFER',diagnosis='Only six genuine minibatches were executed. Of 191 verified eligible labels, only 44 distinct indices were sampled and only one example asked for fire. The frozen candidate did not create a new pre-damage opportunity on its own new held-out maps.',acceptance='Preregister a different curriculum and actual minimum effective optimizer/label coverage with an assertion before seeing a NEW holdout. Match original optimizer, seed, targets and evaluation budgets. Current two held-out maps are test history, not a fresh gate.')])
