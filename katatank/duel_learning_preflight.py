"""Frozen own-data transfer preflight. No opponent execution or new training."""
import argparse,hashlib,json
from pathlib import Path
from katatank.duel_learning_binding import *
def H(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
REPORTS={'root-only':'1d4ac37fb808c04cdedac844f1f2fdbf4fac2c8c61b2f24df5272d9f2f28b3e7','root-plus-own':'bae0ae061c08fe989ebe843caa151506bf28128f7fbc0cd8b98472ec3ec5cfb2'}
COURSES='062df36d44fb9032aaff574485768ee66207b7af72b4835c0fc17c21f042c662'
ROOTS=('20d0daf66647b9d7b68ed55302e3d9689f5dfd70049bde9b7660a6ed76ddd966','6a1e6cc74d2cd39bd44e7215edd116101a302260c2b1502cb630834aca0623e8','c3b0bec33ba1158488c43fde38bf5c65a7a1089b9fcd0fd1bf88ac7697b9fbde','cd25bb665a992173ff3fa7d81dbe7d99be0101bccf7c52e91d37e796cd79aac1')
AUX='efc9d46b9465e6be0304b8ddd71dd6c57db2bfbb382c1b9205e3162762a8b042'
DEV='707c71e590fac502dae5d45837f9b615f90d01c82f5fe36eb3101cf6b481e1dd'
def read(p,h):
 if H(p)!=h:raise ValueError('immutable input mismatch: '+Path(p).name)
 return json.loads(Path(p).read_bytes())
def verify_reports(a,b):
 for m,r in zip(MODES,(a,b)):
  if r['mode']!=m or r['source']['commit']!=TRAIN_COMMIT or r['source']['tree']!=TRAIN_TREE or r['source']['dirty'] is not False or r['source']['fire_profile']!=FIRE or r['initial_weight_bytes_sha256']!=INIT or r['model_sha256']!=WEIGHTS[m] or r['steps']!=720 or r['preflight_all_current_public_masks_and_joint_counts_verified'] is not True:raise ValueError('frozen training report mismatch')
  if any(r['head_before'][k]==r['head_after'][k] for k in ('policy_head','value_head')):raise ValueError('unupdated head')
 if a['head_before']!=b['head_before'] or a['head_after']==b['head_after'] or a['actual_sampling_root']!=b['actual_sampling_root'] or a['actual_sampling_own']!=[] or len(b['actual_sampling_own'])!=720 or a['selected_true_root_courses']!=b['selected_true_root_courses'] or any(a[k]!=b[k] for k in ('root_rows','root_window_rows','root_early_rows','aux_train_rows','aux_holdout_rows')):raise ValueError('not controlled same-initial same-root ablation')
def verify_paths(root_report,own_report,root_ck,own_ck,courses,search,aux,dev):
 a,b=read(root_report,REPORTS['root-only']),read(own_report,REPORTS['root-plus-own']);verify_reports(a,b)
 for mode,p in zip(MODES,(root_ck,own_ck)):
  if H(p)!=WEIGHTS[mode]:raise ValueError('checkpoint SHA differs')
 if H(dev)!=DEV:raise ValueError('not predeclared development map bytes')
 courses,search,aux=map(Path,(courses,search,aux));cr=read(courses/'report.json',COURSES);cf={r['name']:r for r in cr['facts']};ar=read(aux/'report.json',AUX)
 manifest={'courses/report.json':COURSES,'aux/report.json':AUX,'aux/data.npz':H(aux/'data.npz')}
 if manifest['aux/data.npz']!=ar['data_sha']:raise ValueError('aux bytes')
 selected=[];facts=[]
 for i,x in enumerate(ROOTS):
  d=search/f'approach-search-map{i}';r=read(d/'report.json',x);manifest[f'root/{i}/report.json']=x
  for f in r['facts']:
   n=f['name'];npz=d/(n+'.npz');tape=courses/(n+'-positive.json')
   if H(npz)!=f['npz_sha'] or H(tape)!=f['tape_sha'] or f['tape_sha']!=cf[n]['positive']['tape_sha']:raise ValueError('root bytes')
   manifest[f'root/{i}/{n}.npz']=f['npz_sha']
   if n in a['selected_true_root_courses']:selected.append(n);facts.append((npz,tape,f,cf[n]))
 if selected!=a['selected_true_root_courses'] or len(selected)!=8:raise ValueError('selected root set mismatch')
 for n,f in cf.items():
  p=courses/(n+'-positive.json');v=H(p)
  if v!=f['positive']['tape_sha']:raise ValueError('positive tape bytes')
  manifest[f'courses/{n}-positive.json']=v
 return a,b,cf,ar,facts,manifest
def run(x):
 import numpy as np,torch
 from katatank.nn_features import FEATURE_SCHEMA,ACTIONS,encode_public,action_id
 from katatank.duel_2p_train import load_maps,head_digest
 from katatank.duel_provenance import identity
 from katatank.checkpoint import load_checkpoint
 from katatank.nn_model import build_model
 from katatank.native_arena import NativeArena
 from katatank.duel_fire_funnel import physics
 if FEATURE_SCHEMA!=FEATURE:raise ValueError('wrong feature schema')
 torch.set_num_threads(1);torch.manual_seed(11042);m=build_model('b2c16');h=hashlib.sha256()
 for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
 a,b,cf,ar,facts,manifest=verify_paths(x.root_report,x.own_report,x.root_ck,x.own_ck,x.courses,x.search,x.aux,x.dev)
 if h.hexdigest()!=INIT or {k:head_digest(m,k) for k in a['head_before']}!=a['head_before']:raise ValueError('initial model config/hash mismatch')
 maps=load_maps(x.train_maps);dev=load_maps(x.dev);train_geo={g for g,_ in maps[:4]};holdout_geo={g for g,_ in maps[4:6]}
 if train_geo&{g for g,_ in dev} or holdout_geo&{g for g,_ in dev}:raise ValueError('geometry overlap')
 for mode,r,ck in zip(MODES,(a,b),(x.root_ck,x.own_ck)):
  t=load_checkpoint(ck)
  if t.batch_size!=8 or t.state.get('global_step_samples')!=720*8 or set(t.state['tank_train_maps'])!=train_geo or t.state.get('tank_fire_profile')!=FIRE or {k:head_digest(t.model,k) for k in r['head_after']}!=r['head_after']:raise ValueError('actual checkpoint heads/config/training geometry mismatch')
 cols=('spatial','global_input','legal','cell','prep');n=0;root_window=[];root_early=[]
 for npz,tape,f,course in facts:
  with np.load(npz,allow_pickle=False) as z:d={k:z[k] for k in z.files}
  g,row=maps[f['index']];assert g==f['map'];ar0=NativeArena(row['map'],course['spawns'],['scout','heavy'],seed=course['seed'])
  for i,(tick,acts) in enumerate(json.loads(tape.read_bytes())):
   feat=encode_public(*ar0.observation(0));v=d['search_visits'][i];reb=np.zeros_like(v);lo,hi=d['root_joint_offsets'][i:i+2]
   for pair,count in zip(d['root_joint_actions'][lo:hi],d['root_joint_counts'][lo:hi]):reb[pair[0]]+=count
   if tick!=ar0.tick or tick!=d['tick'][i] or any(not np.array_equal(x,d[k][i]) for x,k in zip(feat,cols)) or not np.array_equal(reb,v) or np.any(v<0) or np.any(v[~feat[2]]) or v.sum()!=12:raise ValueError('root mask/visit mismatch')
   if not feat[4] and any(feat[2][j] and act.get('fire') for j,act in enumerate(ACTIONS)):root_window.append(n+i)
   ar0.advance(acts)
  raw,cc=ar0.native_state_bytes()
  if not ar0.terminal or hashlib.sha256(raw+bytes(cc)).hexdigest()!=course['positive']['terminal_sha']:raise ValueError('root terminal')
  root_early.extend((d['own_approach']+n).tolist());n+=len(d['td'])
 if n!=239 or len(root_window)!=94 or len(root_early)!=31:raise ValueError('root count')
 for s in a['actual_sampling_root']:
  if len(s)!=8 or not set(s[:4])<=set(root_window) or not set(s[4:])<=set(root_early):raise ValueError('root sampling outside declared strata')
 auxpath=Path(x.aux)/'data.npz';labels=ar['labels'];by={};actual=set()
 with np.load(auxpath,allow_pickle=False) as z:aux={k:z[k] for k in z.files}
 for i,l in enumerate(labels):
  if (l['name'],l['tick']) in actual:raise ValueError('duplicate aux decision')
  actual.add((l['name'],l['tick']));by.setdefault(l['name'],{})[l['tick']]=(i,l)
 for name,ls in by.items():
  course=cf[name];i=course['index'];g,row=maps[i];arena=NativeArena(row['map'],course['spawns'],['scout','heavy'],seed=course['seed']);p=Path(x.courses)/(name+'-positive.json');seen=set()
  for tick,acts in json.loads(p.read_bytes()):
   if tick in ls:
    j,l=ls[tick];feat=encode_public(*arena.observation(0));ai=action_id(acts[0],False)
    if l['source_tape_sha']!=course['positive']['tape_sha'] or l['map']!=g or l['index']!=i or l['action']!=ai or aux['actions'][j]!=ai or not feat[2][ai] or any(not np.array_equal(v,aux[k][j]) for v,k in zip(feat,cols)):raise ValueError('aux row mismatch')
    if l['kind']=='hit':
     probe=arena.clone();lo=probe.match.S.nextBulletId;_,emit=physics(probe,acts,0)
     if not emit or not any(e['owner']==0 and e['victim']==1 and lo<=e['projectile_id']<probe.match.S.nextBulletId for e in course['positive']['events']):raise ValueError('own hit label')
    elif l['kind']!='approach' or not 60<=tick<course['positive']['first_req']:raise ValueError('approach label')
    seen.add(tick)
   arena.advance(acts)
  raw,cc=arena.native_state_bytes()
  if not arena.terminal or hashlib.sha256(raw+bytes(cc)).hexdigest()!=course['positive']['terminal_sha'] or seen!=set(ls):raise ValueError('aux terminal/coverage')
 for idx in b['actual_sampling_own']:
  if len(idx)!=8 or any(not 0<=j<len(labels) or labels[j]['index']>=4 for j in idx):raise ValueError('heldout sample leak')
 if len(labels)!=696 or len(by)!=48 or sum(l['index']<4 for l in labels)!=463:raise ValueError('aux count')
 root=Path(x.evidence_root).resolve();sample_files={}
 for k,v in manifest.items():
  a0,b0=k.split('/',1)
  p=(Path(x.courses)/b0) if a0=='courses' else (Path(x.aux)/b0) if a0=='aux' else (Path(x.search)/('approach-search-map'+b0.split('/')[0])/b0.split('/',1)[1])
  p=p.resolve()
  if root not in p.parents or H(p)!=v:raise ValueError('sample path outside evidence root')
  sample_files[str(p.relative_to(root))]=v
 for p in (x.root_report,x.own_report,x.root_ck,x.own_ck,x.train_maps,x.dev):
  p=Path(p).resolve()
  if root not in p.parents:raise ValueError('source path outside evidence root')
  sample_files[str(p.relative_to(root))]=H(p)
 doc=dict(schema='katatank-frozen-learning-preflight-v1',source=identity(),repair=LEARNING_REPAIR,model_hashes=WEIGHTS,candidate_sha256=WEIGHTS['root-plus-own'],sample_files=sample_files,training_report_sha256=REPORTS,initial_weight_sha256=INIT,training_source_commit=TRAIN_COMMIT,steps=720,root_rows=n,aux_rows=len(labels),aux_train_rows=463,aux_holdout_rows=233,head_before=a['head_before'],head_after={MODES[0]:a['head_after'],MODES[1]:b['head_after']},sample_manifest=manifest,train_maps=sorted(train_geo),holdout_maps=sorted(holdout_geo),dev_sha256=H(x.dev),optimizer_steps_this_round=0,scope='frozen own-data ablation; verified sample replay, no new training or native wins')
 Path(x.out).write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root-report','own-report','root-ck','own-ck','courses','search','aux','dev','train-maps','evidence-root','out'):p.add_argument('--'+k,required=True)
 run(p.parse_args())
