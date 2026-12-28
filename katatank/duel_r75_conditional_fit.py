"""Actual one-seat conditional search targets, distinct from simultaneous
selfplay. Exact frozen independent original-C evidence; no fabricated opponent
label. Two fresh seed711228 arms equal dose, all16 terminal games retained.
"""
import argparse,collections,gzip,hashlib,json,math,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,snapshot
from katatank.duel_r74_unit_ab import tensorhash,diagnostic
from katatank.duel_r75_registered_eval import registration
from katatank.duel_frontload_course import initial,native,rival,geom
from katatank.duel_provenance import identity
from katatank.nn_features import encode,ACTIONS,FEATURE_SCHEMA
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.policy_target_schema import CONDITIONAL_SCHEMA,CONDITIONAL_SOURCE,LCB_PROFILE,validate_targets
from katatank.td_targets import build_td,mixture,factors
from katatank.duel_event_oracle import Oracle
from katatank.duel_r70_fire_coverage import FIRE,sha
REG='5df83e7ca43ede31ab8a122949ec9cf648017c7b1b4046199ba3587090907f42';FULL='7b6db42a2996302fa9def44aa1df682dafe3294367ae23d5f851cdefded48fcb';INDEP='c94150e7e6e03116f6181c78c2243cb3497ce321a4cda0993758c0fcb83bf806';OWN='943a426e5d063de72905d95aa2159099598ab0bef8d14e341bed2d1e78280295';FP='db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5'
SEED=711228;SAMPLE_SEED=7522841;STEPS=1020;BATCH=8;BLOCKS=(252,510,762,1020)
MODE=('control','guide')
H=lambda b:hashlib.sha256(b).hexdigest()
def register(w,out):
 require(FEATURE_SCHEMA=='katatank-public-subcell-v2','original raw profile')
 root=w/'r75-guide';reg=read(root/'registration.json');rep=read(root/'full-report.json');ind=read(root/'full-independent.json');own=read(root/'win-owner-replay.json')
 require([sha(root/k) for k in ('registration.json','full-report.json','full-independent.json','win-owner-replay.json')]==[REG,FULL,INDEP,OWN],'frozen corpus SHA')
 require(reg['model_fingerprint']==FP and reg['budget']==8 and reg['depth']==2 and reg['guide']['post_noise_mix']==.75 and ind['report_sha']==FULL and own['full_report_sha']==FULL,'source identity')
 require(ind['counts']['rows']==ind['counts']['td_rows']==238 and ind['counts']['rerun_initial_searches']==16,'all independent natural roots')
 require(len(rep['rows'])==len(ind['facts'])==len(own['all_games'])==16,'all complete rows')
 entries=[];positive=0
 for x,y,z in zip(rep['rows'],ind['facts'],own['all_games']):
  require(x['map']==y['map']==z['map'] and x['seat']==y['seat']==z['seat'] and x['mode']==y['mode']==z['mode'] and x['points']==y['points']==z['points'] and x['terminal'] and y['terminal'] and x['td_rows']==y['td_rows'] and x['labels_sha']==y['labels_sha'] and x['trace_sha']==y['trace_sha']==z['trace_sha'],'full bound outcome')
  i=next(r['index'] for r in reg['maps'] if r['map_sha']==x['map']);p=root/f"full-{i}-{x['seat']}-{x['mode']}";require(sha(p/'actual-search.npz')==x['labels_sha'] and sha(p/'trace.json.gz')==x['trace_sha'],'frozen trajectory')
  positive+=int(x['mode']=='guide' and z['pure_active_win'])
  entries.append(dict(index=i,map=x['map'],seat=x['seat'],mode=x['mode'],labels_sha=x['labels_sha'],trace_sha=x['trace_sha'],report_sha=sha(p/'report.json'),rows=x['td_rows'],points=x['points'],pure_active_win=z['pure_active_win'],strict_preinjury_hit=x['strict_preinjury_hit'],hits=len(x['hits']),self_hits=len(x['self_hits'])))
 require(positive==2 and all(e['self_hits']==0 for e in entries if e['mode']=='guide') and sum(x['rows'] for x in entries if x['mode']=='guide')==158 and sum(x['rows'] for x in entries if x['mode']=='control')==80,'controlled experimental positive gate')
 # Original stronger source gate failed; this is specifically an offline
 # experimental learner test, not inheriting its promotion criterion.
 require(rep['advance_gate'] is False,'source gate disclosure')
 out.mkdir(exist_ok=False);manifest=out/'corpus.json'
 dump(manifest,dict(schema=FEATURE_SCHEMA,conditional_data_schema=CONDITIONAL_SCHEMA,conditional_source=CONDITIONAL_SOURCE,complete_corpus=True,training_only=True,positive_gate_passed=True,original_search_promotion_gate=rep['advance_gate'],corpus_reg_sha=REG,full_report_sha=FULL,independent_sha=INDEP,win_owner_sha=OWN,origin_model_fp=FP,origin_source=reg['source'],train_map_hashes=[m['map_sha'] for m in reg['maps']],entries=entries,seed=SEED,steps=STEPS,batch=BATCH,sample_seed=SAMPLE_SEED,scope='all8 control and8 guide natural termini including wins/draw/loss. Guide .75 legal beam hint post-noise prior only; actual MCTS8 depth2 visits, LCB and temperature sampled own actions. No opposing labels; actual original TD. Two offline fresh learners1020 steps (divisible6 original Lookahead), 8160 samples each, fixed equal number of updates per game, complete row coverage, no new maps used for fitting. The original search promotion gate is false and remains false.'))
 registration(w,out/'eval',manifest)
def load(w,out):
 manifest=read(out/'corpus.json');require(manifest['complete_corpus'] and manifest['steps']==STEPS and FEATURE_SCHEMA==manifest['schema'],'manifest')
 root=w/'r75-guide';reg=read(root/'registration.json');require([sha(root/k) for k in ('registration.json','full-report.json','full-independent.json','win-owner-replay.json')]==[REG,FULL,INDEP,OWN],'frozen data')
 chunks={a:[] for a in MODE};facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp);dll=build_td(tmp)
  for e in manifest['entries']:
   r=reg['maps'][e['index']];p=root/f"full-{e['index']}-{e['seat']}-{e['mode']}";require(sha(p/'actual-search.npz')==e['labels_sha'] and sha(p/'trace.json.gz')==e['trace_sha'] and sha(p/'report.json')==e['report_sha'],'trajectory SHA')
   tr=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()));stat=read(p/'report.json')
   with np.load(p/'actual-search.npz',allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
   require(len(x['seat'])==len(tr['actual'])==len(tr['search'])==e['rows'] and np.all(x['seat']==e['seat']) and np.all(x['tick']>=60),'one seat row identity')
   a=initial(r)
   for _ in range(15):a.advance([{},{}])
   require(native(a)==r['initial_sha'],'registered physical root');events=[]
   for i,(q,sr) in enumerate(zip(tr['actual'],tr['search'])):
    seat=e['seat'];require(q['tick']==a.tick==x['tick'][i] and native(a)==sr['root_sha'],'actual root')
    en=encode(a,seat);require(all(np.array_equal(x[key][i],v) for key,v in zip(('spatial','global_input','legal','cell','prep'),en)),'exact features')
    marg=np.zeros(len(ACTIONS),np.int32)
    for pair,n in sr['joint']:
     require(pair[1-seat]==-1 and en[2][pair[seat]] and n>0,'conditioned joint sentinel')
     marg[pair[seat]]+=n
    require(np.array_equal(marg,x['search_visits'][i]) and marg.sum()==8,'true own search marginal')
    actual=q['actual_joint'];require(x['chosen'][i]==q['chosen']==sr['chosen'] and actual[seat]==ACTIONS[x['chosen'][i]] and actual[1-seat]==rival(*a.observation(1-seat)),'actual chosen/response')
    ev=orc.step(a,actual);require(ev==q['events'] and native(a)==q['after_state_sha'],'original native C event parity');events+=ev
   require(a.terminal and native(a)==stat['end_sha'],'actual complete terminal')
   pts,_=a.scores();points=np.array([pts[0],pts[1]],np.float32);require(np.array_equal(points,x['terminal_points']) and points.tolist()==e['points'],'score labels')
   require(not np.any(abs(x['root_nr'])>1e-7) and np.max(abs(x['root_wl']))<=1+1e-6,'root utility')
   wl=(np.clip(x['root_wl'],-1,1)+1)/2;v=np.column_stack((wl,1-wl,np.zeros_like(wl)));p0=points[e['seat']]/100;v=np.vstack((v,[p0,1-p0,0.]));td=np.stack([[mixture(dll,v,j,f) for f in factors(361)] for j in range(len(wl))]);require(np.array_equal(td,x['td']),'exact original one-seat TD')
   x.update(schema=CONDITIONAL_SCHEMA,source=CONDITIONAL_SOURCE,hero_seat=e['seat'],conditional_mode=e['mode'],corpus_receipt_sha=INDEP,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic')
   validate_targets(x);visit=x['search_visits'];tar=x['target_normalized'];facts.append(dict(**e,td_sha=H(td.tobytes()),target_sha=H(tar.tobytes()),visits=int(visit.sum()),fire_visit_rows=int((visit[:,FIRE].sum(1)>0).sum()),fire_visits=int(visit[:,FIRE].sum()),fire_argmax=int(FIRE[tar.argmax(1)].sum()),fire_mass=float(tar[:,FIRE].sum()),multiaction=int(((visit>0).sum(1)>1).sum()),actual_terminal=True))
   chunks[e['mode']].append(x);print('CORPUS',e['mode'],e['index'],e['seat'],len(td),points.tolist(),flush=True)
 require(sum(len(x['seat']) for x in chunks['guide'])==158 and sum(len(x['seat']) for x in chunks['control'])==80,'all rows')
 dump(out/'verified-corpus.json',facts)
 return chunks
def batch(x,ids):
 keys=('spatial','global_input','legal','cell','prep','search_visits','seat','target_weights','target_utilities','target_priors','target_normalized','target_int16','target_scales','target_weight_sq','target_utility_sq')
 return {**{k:x[k][ids] for k in keys},**{k:x[k] for k in ('schema','source','terminal_points','target_profile','target_cpuct','target_coverage_profile','hero_seat','conditional_mode','corpus_receipt_sha')}}
def negative(x):
 tests={}
 for name,patch in [('mixed-seat',dict(seat=1-x['seat'])),('wrong-source',dict(source='simultaneous_marginal_search')),('missing-receipt',dict(corpus_receipt_sha='')),('wrong-processed',dict(target_normalized=np.zeros_like(x['target_normalized'])))]:
  try:validate_targets(dict(x,**patch))
  except ValueError as e:tests[name]=str(e)
  else:raise RuntimeError('negative accepted '+name)
 return tests
def train(w,out):
 manifest=read(out/'corpus.json');ep=read(out/'eval/eval-registration.json');require(identity()==ep['source'] and sha(out/'corpus.json')==ep['corpus_sha'],'frozen training plan')
 chunks=load(w,out);dump(out/'negative-tests.json',negative(chunks['guide'][0]))
 diagnostic_root=w/'r73-encoding-audit';rr=read(diagnostic_root/'report.json');meta=read(diagnostic_root/'states.json')
 with np.load(diagnostic_root/'diagnostic-features.npz',allow_pickle=False) as zz:diag={k:zz[k].copy() for k in zz.files}
 require(len(diag['seat'])==239 if 'seat' in diag else len(diag['cell'])==239,'diagnostic only')
 schedule=np.arange(STEPS)%8
 # Equal per-game update counts in both arms; fixed common game order.
 rg=np.random.default_rng(SAMPLE_SEED);schedule=rg.permutation(schedule)
 roster={};init_sha=None;init_tensor=None
 for mode in MODE:
  x=chunks[mode];rng=np.random.default_rng(SAMPLE_SEED);buckets=[]
  for j,d in enumerate(x):
   n=int((schedule==j).sum())*BATCH;ids=np.concatenate([rng.permutation(len(d['seat'])) for _ in range(math.ceil(n/len(d['seat'])))])[:n];require(set(ids.tolist())==set(range(len(d['seat']))),'complete all rows');buckets.append(iter(ids.tolist()))
  orders=[(int(j),np.array([next(buckets[int(j)]) for _ in range(BATCH)])) for j in schedule]
  folder=out/mode;folder.mkdir(exist_ok=False);dump(folder/'sample-order.json',[[j,ids.tolist()] for j,ids in orders])
  torch.manual_seed(SEED);t=TrainerStep(build_model('b2c16'),BATCH,lr_scale=1.,swa_period=96,optimizer_name='SGD');require(model_fingerprint(t.model)==FP and t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0,'fresh seed')
  tensor=tensorhash(t.model)
  if init_tensor is None:
   init_tensor=tensor;initfile=out/'initial.ckpt';save_checkpoint(t,initfile,'b2c16');init_sha=sha(initfile)
  require(tensor==init_tensor,'identical fresh tensors');before=snapshot(t);params={k:v.detach().clone() for k,v in t.model.named_parameters()};blocks=[dict(step=0,state=before,diag=diagnostic(t.model,diag,meta,rr['candidate_pairs']))];logs=[]
  for step,(j,ids) in enumerate(orders,1):
   u=x[j];b=batch(u,ids);met=t.step(b,u['td'][ids],np.arange(BATCH));gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(g>0 for g in gn.values()),'actual finite gradient')
   require(all(k in met and math.isfinite(met[k]) for k in ('policy_loss_sum','value_loss_sum','td_loss_sum')),'actual original PVT')
   logs.append(dict(step=step,game=j,rows=ids.tolist(),metrics=met,gradients=gn,fire_rows=int((u['search_visits'][ids][:,FIRE].sum(1)>0).sum())))
   if step in BLOCKS:
    blocks.append(dict(step=step,state=snapshot(t),diag=diagnostic(t.model,diag,meta,rr['candidate_pairs']),param_delta={k:float((v.detach()-params[k]).norm()) for k,v in t.model.named_parameters()}));print('BLOCK',mode,step,blocks[-1]['diag']['actions'],flush=True)
  require(t.state['global_step_samples']==STEPS*BATCH and len(logs)==STEPS,'equal full budget')
  t.state['tank_train_maps']=sorted(manifest['train_map_hashes']);t.state['tank_fire_profile']='locked-flight-2p-v3';p=folder/'candidate.ckpt';save_checkpoint(t,p,'b2c16');final=snapshot(t);again=load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD');require(snapshot(again)==final and final['raw']!=before['raw'] and final['optimizer']!=before['optimizer'] and final['swa']!=before['swa'],'full resume')
  counts=collections.Counter((j,int(k)) for j,ids in orders for k in ids)
  dump(folder/'fit.json',dict(source=identity(),schema=CONDITIONAL_SCHEMA,source_tag=CONDITIONAL_SOURCE,mode=mode,corpus_sha=sha(out/'corpus.json'),before=before,after=final,init_tensor_sha=tensor,init_sha=init_sha,candidate_sha=sha(p),order_sha=sha(folder/'sample-order.json'),steps=logs,blocks=blocks,actual_samples=STEPS*BATCH,actual_fire_visit_samples=sum(v['fire_rows'] for v in logs),unique_rows=len(counts),sample_counts={f'{j}:{k}':n for (j,k),n in counts.items()},game_steps=dict(collections.Counter(map(int,schedule))),full_resume=True))
  roster[mode]=dict(file=str(p.relative_to(w)),sha=sha(p),fingerprint=final['raw'])
 roster={'initial':dict(file=str(initfile.relative_to(w)),sha=init_sha,fingerprint=FP),**roster}
 dump(out/'roster.json',dict(registration_sha=sha(out/'eval/eval-registration.json'),corpus_sha=sha(out/'corpus.json'),schema=FEATURE_SCHEMA,positive_gate_passed=True,base_arm='initial',arms=roster))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=register,train=train)[a.stage](a.workspace,a.out)
