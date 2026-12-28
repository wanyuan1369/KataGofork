"""R80 fixed 12-map true conditional course16 PVT, original V15 B2/B4.
All24 guide trajectories including losses/draws, actual two full fresh
architectures, equal source rows and dose. No augmentation/no-warmup/Baby.
"""
import argparse,collections,gzip,hashlib,math,json,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,snapshot
from katatank.duel_r80_registered_eval import registration
from katatank.duel_frontload_course import initial,native,rival,geom
from katatank.duel_provenance import identity
from katatank.nn_features import encode,ACTIONS,FEATURE_SCHEMA
from katatank.nn_model import build_model,forward
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.policy_target_schema import COURSE80_SCHEMA,COURSE80_SOURCE,COURSE80_INDEX_SHA,COURSE80_LABELS,LCB_PROFILE,validate_targets
from katatank.td_targets import build_td,mixture,factors
from katatank.duel_event_oracle import Oracle
from katatank.duel_r70_fire_coverage import FIRE,sha
REG='8534a1ca7abedefe8b88be458b853c33eead3fff59ed54113f443deb33f5ce84'
BATCHES=('ae7c440aadb61ac8eac06a32de7f05cdb23a941a5757d24b5a35d07142487b9c','a8655b92601bb5740bf34c3d78f8897959b0293641ca0b544f51da4745cb654d','af1c4f40ae5d758d5ad44af5a7fd09c86846f7ab95f1463798d4d7e3a6e0d54b')
SOURCE='1c03060e134c14eb991b40a1f39fc04bed6f30f5';TREE='29bd9690f7889a6992f841025e93198369e9e23d';FP='db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5'
SEED=711228;SAMPLE_SEED=8022847;STEPS=2040;BS=8;BLOCKS=(510,1020,1530,2040);CONFIGS=('b2c16','b4c32')
H=lambda b:hashlib.sha256(b).hexdigest()
def register(w,out):
 require(FEATURE_SCHEMA=='katatank-public-subcell-v2','raw schema');out.mkdir(exist_ok=False)
 root=w/'r79-course';reg=read(root/'registration.json');idx=read(root/'verified-final-index.json')
 require(sha(root/'registration.json')==REG and sha(root/'verified-final-index.json')==COURSE80_INDEX_SHA,'exact independently verified index')
 require(reg['source']['commit']==SOURCE and reg['source']['tree']==TREE and not reg['source']['dirty'] and reg['model_fingerprint']==FP and reg['budget']==16 and reg['guide']['post_noise_mix']=={'control':0.,'guide':.2},'actual source')
 require(idx['counts']['rows']==idx['counts']['td_rows']==971 and idx['counts']['rerun_initial_searches']==48 and idx['counts']['conditional_edges']==11327 and len(idx['facts'])==48,'all independent facts')
 allfacts=[];refs=[]
 for i,ref in enumerate(idx['batches']):
  p=root/ref['file'];require(ref['sha']==BATCHES[i] and sha(p)==BATCHES[i],'exact batch receipt');r=read(p);require(r['source']==reg['source'] and len(r['facts'])==16 and r['counts']['rows']==r['counts']['td_rows'] and r['counts']['rerun_initial_searches']==16,'full independent batch')
  prefix=(4,8,12)[i];pr=root/f'prefix-{prefix}-report.json';require(sha(pr)==r['report_sha'],'original report binding')
  refs.append(dict(file=ref['file'],sha=ref['sha'],report=str(pr.relative_to(root)),report_sha=r['report_sha'],counts=r['counts']));allfacts+=r['facts']
 require(allfacts==idx['facts'],'exact 48 receipt index')
 full=read(root/'prefix-12-report.json');require(full['registration_sha']==REG and len(full['rows'])==48,'all report keys')
 entries=[];seen=set()
 for f in idx['facts']:
  i=next(x['index'] for x in reg['maps'] if x['map_sha']==f['map']);key=(i,f['seat'],f['mode']);require(key not in seen and f['terminal'],'complete unique keys');seen.add(key)
  p=root/f'full-{i}-{f["seat"]}-{f["mode"]}';r=read(p/'report.json');pr=next(x for x in full['rows'] if x['map']==f['map'] and x['seat']==f['seat'] and x['mode']==f['mode'])
  require(r['terminal'] and r['points']==f['points']==pr['points'] and r['td_rows']==f['td_rows']==pr['td_rows'] and r['labels_sha']==f['labels_sha']==pr['labels_sha']==sha(p/'actual-search.npz') and r['trace_sha']==f['trace_sha']==pr['trace_sha']==sha(p/'trace.json.gz'),'actual terminal report')
  entries.append(dict(index=i,map=f['map'],seat=f['seat'],mode=f['mode'],report_sha=sha(p/'report.json'),labels_sha=f['labels_sha'],trace_sha=f['trace_sha'],rows=f['td_rows'],points=f['points'],pure_active_win=f['pure_active_win'],effective_hits=f['effective_own_hits'],batch_receipt=BATCHES[i//4]))
 require(seen=={(i,s,m) for i in range(12) for s in (0,1) for m in ('control','guide')},'all expected keys')
 guide=[e for e in entries if e['mode']=='guide'];require(len(guide)==24 and sum(e['rows'] for e in guide)==580 and sum(e['pure_active_win'] for e in guide)==14 and sum(e['effective_hits'] for e in guide)==56,'actual positive corpus')
 # Equal 85 batches for each of24 complete games (2040 =24*85).
 rng=np.random.default_rng(SAMPLE_SEED);seq=rng.permutation(np.tile(np.arange(24),STEPS//24));require(len(seq)==STEPS,'fixed order')
 queues=[]
 for e in guide:
  n=e['rows'];ids=np.concatenate([rng.permutation(n) for _ in range(math.ceil((STEPS//24*BS)/n))])[:STEPS//24*BS];require(len(set(ids))==n,'full source coverage');queues.append(iter(ids.tolist()))
 order=[[int(j),[next(queues[int(j)]) for _ in range(BS)]] for j in seq]
 dump(out/'sample-order.json',order)
 manifest=out/'corpus.json';dump(manifest,dict(schema=FEATURE_SCHEMA,data_schema=COURSE80_SCHEMA,source_tag=COURSE80_SOURCE,complete_corpus=True,training_only=True,positive_gate_passed=True,origin_source=reg['source'],origin_fp=FP,registration_sha=REG,index_sha=COURSE80_INDEX_SHA,batches=refs,train_map_hashes=[m['map_sha'] for m in reg['maps']],all48_entries=entries,guide_entries=guide,source_stats=idx['summary'],source_counts=idx['counts'],configs=CONFIGS,seed=SEED,steps=STEPS,batch=BS,order_sha=sha(out/'sample-order.json'),sample_seed=SAMPLE_SEED,actual_source_mix=.2,scope='Complete R79 24 guide confirmed natural-terminal source trajectories, including all losses and draws; other24 control receipts kept but not trained in this architecture-only comparison. Guide prior .20 only, actual 16visit depth2 processed LCB targets and authentic one-seat TD, original early/late temperature. Two fresh original V15 configurations B2/B4, same exact data/order/seed, original warmup default and PVT SGD/SWA, 2040×8 (85 batches/game, full580 row coverage). No teacher actions substituted, no symmetry/no-warmup, no old model weights. No Baby or ordinary official tests.'))
 registration(w,out/'eval',manifest)
def load(w,out):
 manifest=read(out/'corpus.json');root=w/'r79-course';reg=read(root/'registration.json');require(sha(root/'registration.json')==REG and sha(root/'verified-final-index.json')==COURSE80_INDEX_SHA,'exact corpus')
 chunks=[];facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp);dll=build_td(tmp)
  for e in manifest['guide_entries']:
   r=reg['maps'][e['index']];p=root/f"full-{e['index']}-{e['seat']}-guide";require(sha(p/'actual-search.npz')==e['labels_sha'] and sha(p/'trace.json.gz')==e['trace_sha'] and sha(p/'report.json')==e['report_sha'],'actual full archive SHA')
   tr=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()));stat=read(p/'report.json')
   with np.load(p/'actual-search.npz',allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
   require(len(x['seat'])==len(tr['actual'])==len(tr['search'])==e['rows'] and np.all(x['seat']==e['seat']),'one seat actual rows')
   a=initial(r)
   for _ in range(15):a.advance([{},{}])
   require(native(a)==r['initial_sha'],'exact initial physical root')
   for i,(q,sr) in enumerate(zip(tr['actual'],tr['search'])):
    seat=e['seat'];require(q['tick']==a.tick==x['tick'][i] and native(a)==sr['root_sha'],'actual root identity');en=encode(a,seat);require(all(np.array_equal(x[k][i],v) for k,v in zip(('spatial','global_input','legal','cell','prep'),en)),'actual public features')
    mar=np.zeros(len(ACTIONS),np.int32)
    for pair,n in sr['joint']:
     require(pair[1-seat]==-1 and en[2][pair[seat]] and n>0,'conditional edge sentinel');mar[pair[seat]]+=n
    require(np.array_equal(mar,x['search_visits'][i]) and mar.sum()==16,'real16 own marginal')
    actual=q['actual_joint'];require(x['chosen'][i]==q['chosen']==sr['chosen'] and actual[seat]==ACTIONS[x['chosen'][i]] and actual[1-seat]==rival(*a.observation(1-seat)),'actual active own response')
    ev=orc.step(a,actual);require(ev==q['events'] and native(a)==q['after_state_sha'],'raw C event parity')
   require(a.terminal and native(a)==stat['end_sha'],'full terminal')
   pts,_=a.scores();points=np.array([pts[0],pts[1]],np.float32);require(np.array_equal(points,x['terminal_points']) and points.tolist()==e['points'],'terminal score exact')
   require(not np.any(abs(x['root_nr'])>1e-7),'root utility')
   wl=(np.clip(x['root_wl'],-1,1)+1)/2;v=np.column_stack((wl,1-wl,np.zeros_like(wl)));p0=points[e['seat']]/100;v=np.vstack((v,[p0,1-p0,0.]));td=np.stack([[mixture(dll,v,j,f) for f in factors(361)] for j in range(len(wl))]);require(np.array_equal(td,x['td']),'real original TD exact')
   x.update(schema=COURSE80_SCHEMA,source=COURSE80_SOURCE,hero_seat=e['seat'],conditional_mode='guide',corpus_receipt_sha=COURSE80_INDEX_SHA,course_label_sha=e['labels_sha'],course_map_sha=e['map'],course_batch_receipt_sha=e['batch_receipt'],target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic')
   validate_targets(x);x["course_row_ids"]=np.arange(len(x["seat"]),dtype=np.int64);from katatank.course80_row_commitment import validate_bound_rows;validate_bound_rows(x,x["td"]);target=x['target_normalized'];vis=x['search_visits'];facts.append(dict(**e,td_sha=H(td.tobytes()),target_sha=H(target.tobytes()),multi_visit_rows=int(((vis>0).sum(1)>1).sum()),fire_visit_rows=int((vis[:,FIRE].sum(1)>0).sum()),fire_visits=int(vis[:,FIRE].sum()),fire_mass=float(target[:,FIRE].sum()),fire_top_rows=int(FIRE[target.argmax(1)].sum()),actual_fire_requests=sum(int(FIRE[k]) for k in x['chosen'])));chunks.append(x)
   print('COURSE16_REPLAY',e['index'],e['seat'],len(td),e['points'],flush=True)
 require(len(chunks)==24 and sum(len(x['seat']) for x in chunks)==580 and sum(x['multi_visit_rows'] for x in facts)==580,'all diversified guide rows')
 return chunks,facts
def batch(x,ids):
 from katatank.course80_row_commitment import FIELDS
 keys=tuple(FIELDS)+("course_row_ids",)
 return {**{k:x[k][ids] for k in keys},**{k:x[k] for k in ('schema','source','terminal_points','target_profile','target_cpuct','target_coverage_profile','hero_seat','conditional_mode','corpus_receipt_sha','course_label_sha','course_map_sha','course_batch_receipt_sha')}}
def negatives(x):
 tests={}
 for k,patch in [('fake-index',dict(corpus_receipt_sha='a'*64)),('fake-label',dict(course_label_sha='b'*64)),('wrong-batch',dict(course_batch_receipt_sha=BATCHES[2])),('wrong-source',dict(source='simultaneous_marginal_search')),('old8-visits',dict(search_visits=x['search_visits']//2)),('mixed-seat',dict(seat=1-x['seat']))]:
  try:validate_targets(dict(x,**patch))
  except ValueError as ex:tests[k]=str(ex)
  else:raise RuntimeError('negative accepted '+k)
 return tests
def metrics(m,chunks):
 m.eval();n=0;total=np.zeros(3);tops=0;actual_match=0;fire_top=0;fire_top_match=0;fire_massrows=0;fire_pred=0;chosen_mass=[];margins=[];fm=[];acts=collections.Counter()
 with torch.no_grad():
  for x in chunks:
   ids=np.arange(len(x['seat']));b=batch(x,ids);parts=loss_parts(m,b,x['td'],ids);total+=np.array([float(z) for z in parts]);n+=len(ids)
   z,_,_=forward(m,*[torch.from_numpy(x[k]) for k in ('spatial','global_input','legal','cell','prep')]);lo=z[:,0].numpy();a=lo.argmax(1);tar=x['target_normalized'];top=tar.argmax(1);isf=FIRE[top];fmass=tar[:,FIRE].sum(1)>0
   tops+=int((tar[np.arange(len(ids)),a]==tar.max(1)).sum());actual_match+=int((a==x['chosen']).sum());fire_top+=int(isf.sum());fire_top_match+=int((FIRE[a]&isf&(tar[np.arange(len(ids)),a]==tar.max(1))).sum());fire_massrows+=int(fmass.sum());fire_pred+=int((FIRE[a]&fmass).sum());chosen_mass.extend(tar[np.arange(len(ids)),a].tolist());acts.update(map(int,a))
   for i,k in enumerate(top):
    alt=lo[i].copy();alt[k]=-np.inf;margins.append(float(lo[i,k]-alt.max()))
   for i,k in enumerate(top):
    if isf[i]:alt=lo[i].copy();alt[k]=-np.inf;fm.append(float(lo[i,k]-alt.max()))
 require(n==580,'all true target diagnostics')
 return dict(rows=n,processed_top_set_match=tops,behavior_chosen_match=actual_match,fire_top_rows=fire_top,fire_top_match=fire_top_match,fire_mass_rows=fire_massrows,fire_chosen_when_mass=fire_pred,mean_target_mass_at_argmax=float(np.mean(chosen_mass)),mean_top_margin=float(np.mean(margins)),fire_top_margins=fm,mean_policy_loss=float(total[0]/n),mean_value_loss=float(total[1]/n),mean_TD_loss=float(total[2]/n),action_counts=dict(acts))
def diag(m,ds,meta):
 m.eval();sp,g,l,c,p=[ds[k] for k in ('spatial','global_input','legal','cell','prep')];capture=[];tcap=[]
 h=m.policy_head.conv2p.register_forward_pre_hook(lambda _,a:capture.append(a[0].detach().numpy()));hh=m.policy_head.conv1p.register_forward_pre_hook(lambda _,a:tcap.append(a[0].detach().numpy()));zz=[];features=[];trunk=[]
 with torch.no_grad():
  for ids in np.array_split(np.arange(len(c)),math.ceil(len(c)/16)):
   capture.clear();tcap.clear();z,_,_=forward(m,*[torch.from_numpy(x[ids]) for x in (sp,g,l,c,p)]);zz.extend(z[:,0].numpy());f=capture[0].reshape(len(ids),m.c_p1,-1);tf=tcap[0].reshape(len(ids),m.c_trunk,-1);features.extend(f[np.arange(len(ids)),:,c[ids]]);trunk.extend(tf[np.arange(len(ids)),:,c[ids]])
 h.remove();hh.remove();z=np.array(zz);f=np.array(features);a=z.argmax(1);tc=np.array(trunk);order=[tuple(np.flatnonzero(q)[np.argsort(-v[q],kind='stable')]) for q,v in zip(l,z)]
 opp=[(i,j) for i in range(len(c)) for j in range(i) if meta[i]['mask']==meta[j]['mask'] and abs(meta[i]['bearing'])>=.18 and abs(meta[j]['bearing'])>=.18 and meta[i]['bearing']*meta[j]['bearing']<0]
 return dict(readout_channels=m.c_p1,rank=int(np.linalg.matrix_rank(f.astype(np.float64))),trunk_rank=int(np.linalg.matrix_rank(tc.astype(np.float64))),positive_channels=(f>0).sum(0).tolist(),actions=dict(collections.Counter(map(int,a))),opposite_pairs=len(opp),same_action_pairs=sum(int(a[i]==a[j]) for i,j in opp),same_order_pairs=sum(order[i]==order[j] for i,j in opp))
def train(w,out,config):
 require(config in CONFIGS,'declared configs');manifest=read(out/'corpus.json');ep=read(out/'eval/eval-registration.json');require(identity()==ep['source'] and sha(out/'corpus.json')==ep['corpus_sha'] and sha(out/'sample-order.json')==manifest['order_sha'],'frozen manifest')
 folder=out/config;folder.mkdir(exist_ok=False);chunks,facts=load(w,out);dump(folder/'verified-rows.json',facts);dump(folder/'negative-tests.json',negatives(chunks[0]))
 order=read(out/'sample-order.json');require(len(order)==STEPS and all(len(ids)==BS for _,ids in order),'exact shared dose')
 for j,x in enumerate(chunks):require(set(i for k,ids in order if k==j for i in ids)==set(range(len(x['seat']))),'complete source coverage')
 di=w/'r73-encoding-audit';meta=read(di/'states.json')
 with np.load(di/'diagnostic-features.npz',allow_pickle=False) as z:ds={k:z[k].copy() for k in z.files}
 torch.manual_seed(SEED);t=TrainerStep(build_model(config),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD',registered_course=COURSE80_SCHEMA)
 require(t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0 and not t.env['no_lr_warmup'],'fresh original default')
 if config=='b2c16':require(model_fingerprint(t.model)==FP,'same original initial B2 fingerprint')
 before=snapshot(t);init=folder/'initial.ckpt';save_checkpoint(t,init,config);parameters=sum(p.numel() for p in t.model.parameters());params={k:p.detach().clone() for k,p in t.model.named_parameters()};blocks=[dict(step=0,state=before,metrics=metrics(t.model,chunks),diag=diag(t.model,ds,meta))];logs=[]
 for step,(j,ids) in enumerate(order,1):
  ids=np.array(ids);x=chunks[j];b=batch(x,ids);met=t.step(b,x['td'][ids],np.arange(BS));gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(g>0 for g in gn.values()),'real gradients')
  require(all(k in met and math.isfinite(met[k]) for k in ('policy_loss_sum','value_loss_sum','td_loss_sum')),'original PVT values')
  logs.append(dict(step=step,game=j,rows=ids.tolist(),metrics=met,gradients=gn,fire_visit_rows=int((x['search_visits'][ids][:,FIRE].sum(1)>0).sum())))
  if step in BLOCKS:
   b=dict(step=step,state=snapshot(t),metrics=metrics(t.model,chunks),diag=diag(t.model,ds,meta),parameter_delta={k:float((p.detach()-params[k]).norm()) for k,p in t.model.named_parameters()});blocks.append(b);print(config,'BLOCK',step,b['metrics']['processed_top_set_match'],b['metrics']['fire_top_match'],b['diag']['actions'],flush=True)
 require(len(logs)==STEPS and t.state['global_step_samples']==STEPS*BS,'real equal dose')
 t.state['tank_train_maps']=sorted(manifest['train_map_hashes']);t.state['tank_fire_profile']='locked-flight-2p-v3';p=folder/'candidate.ckpt';save_checkpoint(t,p,config);after=snapshot(t);again=load_checkpoint(p,expected_config=config,expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=False,expected_registered_registry=t.state['tank_registered_binding']['registry_sha'],expected_file_sha256=sha(p));require(snapshot(again)==after and after['raw']!=before['raw'] and after['optimizer']!=before['optimizer'] and after['swa']!=before['swa'],'resume exact')
 counts=collections.Counter((j,int(k)) for j,ids in order for k in ids);require(len(counts)==580,'all580 rows')
 dump(folder/'fit.json',dict(source=identity(),config=config,params=parameters,schema=COURSE80_SCHEMA,source_tag=COURSE80_SOURCE,corpus_sha=sha(out/'corpus.json'),order_sha=sha(out/'sample-order.json'),proof_sha=sha(folder/'verified-rows.json'),before=before,after=after,steps=logs,blocks=blocks,initial_sha=sha(init),candidate_sha=sha(p),actual_samples=STEPS*BS,actual_fire_visit_samples=sum(x['fire_visit_rows'] for x in logs),unique_rows=len(counts),sample_count_receipt={f'{j}:{k}':n for (j,k),n in counts.items()},full_resume=True))
def roster(w,out):
 ep=read(out/'eval/eval-registration.json');arms={};proofs=[]
 for config in CONFIGS:
  q=out/config;f=read(q/'fit.json');require(f['source']==identity() and f['corpus_sha']==sha(out/'corpus.json') and f['order_sha']==sha(out/'sample-order.json') and f['actual_samples']==STEPS*BS and f['unique_rows']==580,'same full frozen learners')
  proofs.append(f['proof_sha'])
  for stage,p,key,fp in [('initial',q/'initial.ckpt','initial_sha',f['before']['raw']),('trained',q/'candidate.ckpt','candidate_sha',f['after']['raw'])]:
   require(sha(p)==f[key],'exact roster model');arms[config+'-'+stage]=dict(file=str(p.relative_to(w)),sha=f[key],fingerprint=fp,config=config,no_lr_warmup=False,registry_sha=__import__('katatank.course80_row_commitment',fromlist=['REGISTRY_SHA']).REGISTRY_SHA)
 require(proofs[0]==proofs[1],'exact same independently verified corpus')
 dump(out/'roster.json',dict(registration_sha=sha(out/'eval/eval-registration.json'),corpus_sha=sha(out/'corpus.json'),schema=FEATURE_SCHEMA,positive_gate_passed=True,base_arm='b2c16-trained',arms=arms))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train','roster'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--config',choices=CONFIGS);a=p.parse_args();setup()
 if a.stage=='register':register(a.workspace,a.out)
 elif a.stage=='train':train(a.workspace,a.out,a.config)
 else:roster(a.workspace,a.out)
