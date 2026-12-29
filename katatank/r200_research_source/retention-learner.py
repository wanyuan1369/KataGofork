"""R197 independent reviewed natural-generation writer/learner; no default entry.
CLI always requires external exact admission file. No online games, no synthetic
terminal labels, no unofficial automatic model promotion. Research scale only."""
import argparse,hashlib,json,time,math
from pathlib import Path
import numpy as np
from katatank.duel_r197_writer import *
from katatank.policy_target_schema import SCHEMA,LCB_PROFILE,validate_targets,policy_target
from katatank.nn_features import ACTION_SCHEMA,ACTION_COUNT,SPATIAL,GLOBAL,POS_LEN
from katatank.play_selection_lcb import ChildStats
from katatank.td_targets import build_td,mixture,factors
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.registered_mechanics import group_spec,environment_contract,live_digest
EXPECTED_PARENT='c212175219b3769b181ccf1b26562aaec9b3a4e496ea9c1b39451d74e8699ed9'
REQUIRED=('spatial','global_input','legal','cell','prep','search_visits','target_weights','target_utilities','target_priors','target_scales','target_int16','target_normalized','target_weight_sq','target_utility_sq','seat','tick','chosen','behavior_weights','raw_policy','raw_value_prob','root_value_wl','root_value_nr','budget','base_weight','cheap','row_id','target_coverage_profile','target_cpuct','row_terminal_points')
FIELDS=('spatial','global_input','legal','cell','prep','search_visits','target_weights','target_utilities','target_priors','target_scales','target_int16','target_normalized','target_weight_sq','target_utility_sq','seat','chosen','row_terminal_points')
TOKEN=object()
def read(p):return json.loads(Path(p).read_text())
def put(p,x):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(canonical(x));tmp.replace(p)
def npz(p):
 with np.load(p,allow_pickle=False) as q:return {k:q[k] for k in q.files}
def data_digest(x):
 h=hashlib.sha256()
 for k,v in sorted(x.items()):
  if isinstance(v,np.ndarray):
   v=np.ascontiguousarray(v);h.update(canonical([k,str(v.dtype),list(v.shape)]));h.update(v.tobytes())
  else:h.update(canonical([k,v]))
 return h.hexdigest()
def exact(a,b):return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
def path_in(base,name):
 p=(base/name).resolve();need(p.is_relative_to(base.resolve()),'manifest path outside scope');return p
def fingerprints(t):
 return dict(raw=model_fingerprint(t.model),swa=model_fingerprint(t.swa_model),swa_module=model_fingerprint(t.swa_model.module),swa_n=int(t.swa_model.n_averaged),optimizer=optimizer_digest(t.optimizer.state_dict()),samples=t.state['global_step_samples'],swa_accum=t.state['swa_sample_accum'],mechanics=live_digest(t))
def producer(t):
 return model_fingerprint(t.swa_model.module if int(t.swa_model.n_averaged)>0 else t.model)
def validate_row(d,i):
 # Each row has its genuine cap and root coverage metadata; do not flatten it
 # to a false common profile. The established original policy validator checks
 # processed target from true moments before this row is admitted.
 one={k:d[k][i:i+1] for k in FIELDS}
 one.update(schema=SCHEMA,source='simultaneous_marginal_search',action_schema=ACTION_SCHEMA,target_profile=LCB_PROFILE,target_cpuct=float(d['target_cpuct'][i]),target_coverage_profile=str(d['target_coverage_profile'][i]))
 validate_targets(one)
 v=d['search_visits'][i];m=d['legal'][i];w=d['target_weights'][i];p=d['target_priors'][i];u=d['target_utilities'][i];scale=d['target_scales'][i]
 children=[ChildStats(int(v[a]),int(v[a]),float(w[a]),float(d['target_weight_sq'][i,a]),float(u[a]),float(d['target_utility_sq'][i,a]),0.,0.) for a in np.flatnonzero(v)]
 continuous=policy_target(v,w,p,u,m,scale,lcb=True,lcb_children=children,seat=int(d['seat'][i]),continuous_selection=True)
 raw=policy_target(v,w,p,u,m,scale,behavior_weights=True)
 need(np.array_equal(raw,d['behavior_weights'][i]),'actual nonLCB behavior selection mismatch')
 return continuous
def validate_game(folder,item,r,td,d,dll,tdlib,gen):
 n=len(d['row_id']);need(n>0 and set(REQUIRED)<=set(d) and all(v.ndim>0 and len(v)==n for v in d.values()),'learner row schema')
 need(d['spatial'].shape==(n,SPATIAL,POS_LEN,POS_LEN) and d['global_input'].shape==(n,GLOBAL) and d['legal'].shape==(n,ACTION_COUNT) and d['legal'].dtype==bool and d['search_visits'].shape==d['legal'].shape and np.isfinite(d['spatial']).all() and np.isfinite(d['global_input']).all(),'input shape')
 need(td.shape==(n,3,3) and td.dtype==np.float32 and prob(td),'TD shape')
 need(len(set(d['row_id'].tolist()))==n and all(len(x)==64 and all(c in '0123456789abcdef' for c in x) for x in d['row_id']),'unique original IDs')
 need(len(set(zip(d['tick'].tolist(),d['seat'].tolist())))==n and np.isin(d['seat'],[0,1]).all() and np.isin(d['budget'],[2,12]).all() and np.array_equal(d['cheap'],d['budget']==2) and np.array_equal(d['base_weight'],(~d['cheap'].astype(bool)).astype(d['base_weight'].dtype)) and np.array_equal(d['search_visits'].sum(1),d['budget']),'raw budget and cap')
 need(np.all(d['target_cpuct']==1.1) and np.array_equal(d['target_coverage_profile'],np.where(d['cheap'],'baseline','upstream-selfplay1-coverage-diagnostic')),'per-row actual coverage')
 need(prob(d['raw_policy']) and prob(d['raw_value_prob']) and not np.any(d['raw_policy'][~d['legal']]) and not np.any(d['target_priors'][~d['legal']]),'raw public distribution support')
 need(np.all(d['search_visits']>=0) and not np.any(d['search_visits'][~d['legal']]) and np.all(d['legal'][np.arange(n),d['chosen']]),'visits/chosen support')
 points=np.asarray(r['points'],np.float64);need(points.shape==(2,) and np.isin(points,[0.,50.,100.]).all() and points.sum()==100. and np.array_equal(d['row_terminal_points'],points[d['seat']]),'true row terminal points')
 rf=r['root_files'];need(r['terminal'] is True and len(rf)==r['roots'] and len(rf)>0,'full terminal/root manifest')
 at=0
 for root in rf:
  npzpath=path_in(folder,root['npz']);jpath=path_in(folder,root['json'])
  need(sha(npzpath)==root['npz_sha'] and sha(jpath)==root['json_sha'],'root archive hash')
  one=npz(npzpath);trace=read(jpath);k=len(one['row_id'])
  need(k>0 and set(one)==set(d)-{'row_terminal_points'} and all((np.array_equal(one[name],d[name][at:at+k]) if one[name].dtype.kind==d[name].dtype.kind=='U' else exact(one[name],d[name][at:at+k])) for name in one),'root rows must equal exact learner concatenation (Unicode width may widen)')
  need(trace['producer']==r['producer'] and trace['tick']==int(one['tick'][0]) and trace['row_sha']==root['npz_sha'],'actual root producer/row hash')
  budget=int(trace['config']['budget'])
  need(sum(int(count) for pair,count in trace['joint'])==budget and int(sum(one['search_visits'].sum(1)))==k*budget and trace['real_seats']==one['seat'].tolist() and all(int(x)==budget for x in one['budget']),'true common root cap')
  for j in range(k):
   seat=int(one['seat'][j]);v=np.zeros(ACTION_COUNT,np.int64)
   for pair,count in trace['joint']:
    need(type(count)==int and count>0 and 0<=pair[seat]<ACTION_COUNT,'actual joint edge')
    v[pair[seat]]+=count
   need(np.array_equal(v,one['search_visits'][j]) and trace['behavior'][str(seat)]['chosen']==int(one['chosen'][j]) and np.array_equal(trace['behavior'][str(seat)]['weights'],one['behavior_weights'][j]),'root joint marginal and actual choice')
  need(bool(trace['config']['cheap'])==bool(one['cheap'][0]) and bool(trace['config']['noise'])!=bool(one['cheap'][0]),'actual cheap/noise config')
  for j in range(k):
   ident=dict(scope='R197-generation-row-v1',generation=gen,game=item['game_key'],map=item['map_sha'],seed=item['seed'],seat=int(one['seat'][j]),tick=int(one['tick'][j]),producer=r['producer'],root=trace['before_sha'])
   need(hashlib.sha256(canonical(ident)).hexdigest()==str(one['row_id'][j]),'canonical original row identity')
  at+=k
 need(at==n,'no omitted raw roots')
 seats=sorted(set(d['seat'].tolist()));need(seats==([0,1] if item['role']=='self' else [item['hero_seat']]),'own real seat only')
 continuous=np.stack([validate_row(d,i) for i in range(n)])
 records=[];copies=np.zeros(n,np.int32)
 for s in seats:
  ix=np.flatnonzero(d['seat']==s);need(np.array_equal(d['tick'][ix],np.arange(len(ix))*4),'contiguous real seat history from prep')
  # Independent original TD recomputation for every row, including cheap.
  vals=value_seq(d['root_value_wl'][ix],d['root_value_nr'][ix],points[s])
  verified=np.asarray([[mixture(tdlib,vals,j,f) for f in factors(361)] for j in range(len(ix))],np.float32)
  need(np.array_equal(verified,td[ix]),'exact original TD recomputation')
  seed=int.from_bytes(hashlib.sha256(canonical(['r197-writer',gen,item['game_key'],s,item['receipt_sha']])).digest()[:8],'little')
  out=write_seat(dll,d['base_weight'][ix],continuous[ix],d['target_priors'][ix],d['legal'][ix],d['raw_value_prob'][ix],d['root_value_wl'][ix],d['root_value_nr'][ix],points[s],seed)
  copies[ix]=out['copies']
  for k,j in enumerate(ix):
   records.append(dict(row_id=str(d['row_id'][j]),row=int(j),seat=int(s),tick=int(d['tick'][j]),copy_count=int(out['copies'][k]),base=float(out['base'][k]),policy_kl=float(out['policy_kl'][k]),value_kl=float(out['value_kl'][k]),unrounded=float(out['unrounded'][k]),draw=float(out['draws'][k]),seed=seed,continuous_sha=data_digest({'selection':continuous[j]}),row_sha=data_digest({**{name:d[name][j:j+1] for name in d},'td':td[j:j+1]})))
 return records,copies
class Corpus:
 def __init__(self,base,admission,expected,out,dll,tdlib):
  self.base=base.resolve();self.admission=admission.resolve();self.expected=expected;a=read(admission)
  need(not git('status','--porcelain','--untracked-files=normal').strip() and sha(admission)==expected and a['approved'] is True and a['scope']=='R200-all-written-retention-ab-v1' and a['learner_source']==source_check()['head'],'exact external training scope')
  self.gen=a['generation'];need(self.gen==1 and len(a['generations'])==2,'fixed two reviewed generations for retention contrast')
  old=read(self.base/'r197-g1-learner-admission.json')
  need(sha(self.base/'r197-g1-learner-admission.json')=='fd750c0101851d8e3c8c7a53168fa69d07d0c1ddcd790fe29049bd84eac36c29' and a['generations']==old['generations'] and a['parent_sha']==old['parent_sha']=='c8faa1a9d7c359a38c6e40147189da1d9e17d375df38a3dda82007f723b9a883' and a['parent_checkpoint']==old['parent_checkpoint'],'fixed original P1 and all 24 independently approved inputs')
  oldreport=self.base/'r197-g1-learner/report.json';oldplan=self.base/'r197-g1-learner/plan.json'
  need(sha(oldreport)=='61eccac5729d64dd6d922111a972b8b5a2491e9555b4006daff40724849598d7' and sha(oldplan)=='04849b128cffb7608949f943773bc33acee5e05ff65f0513f0f515b0e0757c46','fixed original P2 comparison')
  self.oldreport=read(oldreport);self.oldplan=read(oldplan)
  pre=path_in(self.base,a['retention_preflight'])
  need(sha(pre)==a['retention_preflight_sha'] and read(pre)['source']==source_check()['head'],'exact externally authorized retention preflight')
  self.preflight=read(pre)
  self.a=a;self.rows={};self.files=[];all_ids=set();self.gen_manifest=[]
  for generation,auth in enumerate(a['generations']):
   mf=path_in(self.base,auth['manifest']);review=path_in(self.base,auth['independent_review'])
   need(sha(mf)==auth['manifest_sha'] and sha(review)==auth['review_sha'] and auth['independent_pass'] is True,'fixed external audit receipt')
   m=read(mf);need(m['schema']=='r197-generation-manifest-v1' and m['all_natural'] is True and m['generation']==generation and len(m['games'])==12 and len({x['game_key'] for x in m['games']})==12 and auth['approved_receipts']=={x['game_key']:x['receipt_sha'] for x in m['games']},'complete registered twelve-game audited roster')
   self.gen_manifest.append(m)
   for item in m['games']:
    folder=path_in(self.base,item['path']);r=read(folder/'receipt.json')
    need(r['row_ids']==npz(folder/'learner.npz')['row_id'].tolist() and sha(folder/'receipt.json')==item['receipt_sha'] and sha(folder/'learner.npz')==item['learner_sha'] and sha(folder/'td.npy')==item['td_sha'] and sha(path_in(folder,r['tape_file']))==r['tape_sha'],'audited actual archive')
    d=npz(folder/'learner.npz');td=np.load(folder/'td.npy',allow_pickle=False)
    need(item['effective_area']==361 and r['producer']==m['producer'] and r['key']==item['key'] and r['terminal_sha']==item['terminal_sha'],'fixed Tank effective area and roster source')
    records,copies=validate_game(folder,item,r,td,d,dll,tdlib,generation)
    ids=set(d['row_id'].tolist());need(not all_ids&ids,'cross-game duplicated raw identity');all_ids|=ids
    key=f'{generation}:{item["game_key"]}';records_path=out/('writer-'+key.replace(':','-')+'.json')
    put(records_path,dict(generation=generation,game_key=item['game_key'],source_receipt=item['receipt_sha'],records=records))
    self.rows[key]=(d,td);self.files.append(dict(key=key,generation=generation,writer_sha=sha(records_path),raw_rows=len(records),copies=int(copies.sum()),unique_written=int((copies>0).sum()),refs=[(key,j,rep) for j,n in enumerate(copies.tolist()) for rep in range(n)]))
  need(len(self.files)==12*(self.gen+1),'all reviewed files')
  self.current=[x for x in self.files if x['generation']==self.gen]
  total=sum(x['copies'] for x in self.files);new=sum(x['copies'] for x in self.current)
  original_target=window_size(total)
  need(total==2492 and new==1193 and original_target==611 and {x['key']:x['writer_sha'] for x in self.files}==self.oldreport['binding']['writers'],'all genuine original writer bytes and original window')
  # Single causal variant: retain all real written copies (no increasing dose).
  target=total
  picked=[];used=0
  # Deterministic registered generation and ordinal order replaces filesystem
  # mtime; newest whole-file inclusion, keeping fractional copies as exposure.
  for f in reversed(self.files):
   picked.append(f);used+=f['copies']
   if used>=target:break
  refs=[ref for f in picked for ref in f['refs']]
  seed=197320+ self.gen;perm=original_shuffle(seed,np.arange(len(refs)),len(refs))
  self.order=[refs[i] for i in perm];self.all_window_order=list(self.order)
  self.full_stats=dict(raw_rows=sum(x['raw_rows'] for x in self.files),written_copies=total,unique_written=sum(x['unique_written'] for x in self.files),new_copies=new,new_unique=sum(x['unique_written'] for x in self.current),target_window=target,original_target_window=original_target,retention_variant="all-written-copies",actual_whole_file_window=used,window_minimum=192,window_taper_scale=96,picked_files=[x['key'] for x in picked],shuffle_seed=seed,all_writers={x['key']:x['writer_sha'] for x in self.files})
 def schedule(self,t):
  old=t.state.get('tank_r197_binding')
  # 48 samples (=6 optimizer steps) per scaled epoch; original credit 8x
  # new actual written rows, capped at scaled 1536 samples/iteration; keep
  # credit across generations, no re-reading same COPY during a window epoch.
  epoch=48;cap=1536
  if self.gen==0:
   need(old is None and model_fingerprint(t.model)==EXPECTED_PARENT and t.state['global_step_samples']==48,'fixed R148 initial learned parent')
   prior_credit=0;prior_rows=0
  else:
   need(isinstance(old,dict) and old['generation']==self.gen-1 and old['samples']==t.state['global_step_samples'] and old['writers']=={x['key']:x['writer_sha'] for x in self.files if x['generation']<self.gen},'previous writer/checkpoint binding')
   prior_credit=old['remaining_credit'];prior_rows=old['total_written_copies']
  need(prior_rows+self.full_stats['new_copies']==self.full_stats['written_copies'],'monotone written row count')
  credit=min(cap,max(0,prior_credit)+8*self.full_stats['new_copies'])
  need(self.gen==1 and self.oldreport['binding']['planned_samples']==576 and prior_credit==912 and credit==1536,'fixed original P2 dose and credit')
  used=576
  need(used<=min(len(self.order),cap,credit) and used%epoch==0,'fixed original whole epoch dose')
  need(used>=epoch,'insufficient written natural rows/credit for synchronized step')
  self.order=self.order[:used]
  need(self.all_window_order==[tuple(x) for x in self.preflight['full_order']] and self.order==[tuple(x) for x in self.preflight['selected_order']] and hashlib.sha256(canonical(self.order)).hexdigest()==self.preflight['selected_order_sha'],'exact independently preregistered retention order')
  def rowids(refs):return {(k,str(self.rows[k][0]['row_id'][j])) for k,j,rep in refs}
  self.full_stats.update(window_unique=len(rowids(self.all_window_order)),selected_copies=used,selected_unique=len(rowids(self.order)),unselected_window_copies=len(self.all_window_order)-used,unselected_window_unique=len(rowids(self.all_window_order[used:])),outside_window_copies=self.full_stats['written_copies']-len(self.all_window_order))
  self.binding=dict(generation=self.gen,authorization_sha=self.expected,writers=self.full_stats['all_writers'],total_written_copies=self.full_stats['written_copies'],unique_written=self.full_stats['unique_written'],credit_before=credit,remaining_credit=credit-used,epoch_samples=epoch,scale_cap=cap,planned_samples=used,order_sha=hashlib.sha256(canonical(self.order)).hexdigest())
  self.start=t.state['global_step_samples'];self.binding['samples']=self.start+used
  return self.binding
 def batch(self,i):
  refs=self.order[8*i:8*i+8];need(len(refs)==8,'scheduled batch')
  out={}
  for field in FIELDS:out[field]=np.stack([self.rows[k][0][field][j] for k,j,c in refs])
  out.update(schema=SCHEMA,source='r197_verified_mixed_self_and_conditioned',action_schema=ACTION_SCHEMA,r197_refs=[list(x) for x in refs])
  return out,np.stack([self.rows[k][1][j] for k,j,c in refs])
class Scope:
 def __init__(self,c,t,token):
  need(token is TOKEN and t.registered_course is None and t.optimizer_name=='SGD' and t.batch_size==8 and t.swa_period==96 and not any([t.adaptive,t.auxiliary,t.trajectory_auxiliary,t.optimistic,t.processed_player_soft,t.processed_joint_opponent,t.research_no_lr_warmup]),'explicit R197 original PVT scope')
  self.c=c;self.t=t;self.original=live_digest(t);self.refs=environment_contract(t);self.groups=group_spec(t);self.cursor=0;self.pending=False
 def begin(self,t,data,td,rows,timing):
  need(t is self.t and timing is None and not self.pending and sha(self.c.admission)==self.c.expected and self.cursor*8+self.c.start==t.state['global_step_samples'],'R197 scope cursor')
  need(all(x is y for x,y in zip(environment_contract(t),self.refs)) and group_spec(t)==self.groups and live_digest(t)==self.original,'R197 original live mechanics')
  wanted,expected=self.c.batch(self.cursor)
  need(data_digest(data)==data_digest(wanted) and exact(td,expected) and np.array_equal(rows,np.arange(8)),'R197 exact audited batch/TD/order')
  self.pending=True
 def verify_loss(self,data,td,rows):
  need(self.pending,'R197 scope not verified')
  wanted,expected=self.c.batch(self.cursor)
  need(data_digest(data)==data_digest(wanted) and exact(td,expected) and np.array_equal(rows,np.arange(8)),'R197 loss binding')
 def finish(self,t):
  need(self.pending and t is self.t and t.state['global_step_samples']==self.c.start+8*(self.cursor+1) and group_spec(t)==self.groups,'R197 step mechanics')
  self.cursor+=1;self.pending=False;self.original=live_digest(t)
def fit(c,out):
 import torch
 a=c.a;p=path_in(c.base,a['parent_checkpoint']);need(sha(p)==a['parent_sha'],'parent file SHA')
 t=load_checkpoint(p,expected_file_sha256=a['parent_sha'],expected_config='b2c16',expected_batch=8,expected_optimizer='SGD',expected_no_lr_warmup=False)
 m=c.gen_manifest[-1];need(m['producer_checkpoint_sha']==a['parent_sha'] and m['producer_fp']==producer(t),'actual generation from this producer')
 before=fingerprints(t);binding=c.schedule(t);put(out/'plan.json',dict(binding=binding,window=c.full_stats,order=c.order,whole_window_order=c.all_window_order,parent=before,scope='R200 all-written retention variant, fixed original 576 exposures, same exact upstream shuffle AST/seed, credit and one epoch=48; not original default window'))
 s=Scope(c,t,TOKEN);count=len(c.order)//8
 for i in range(count):
  d,td=c.batch(i);start=time.perf_counter();lr=[float(g['lr']) for g in t.optimizer.param_groups];wd=[float(g['weight_decay']) for g in t.optimizer.param_groups]
  metric=t.step(d,td,np.arange(8),r197_scope=s)
  norms={k:None if v.grad is None else float(v.grad.norm()) for k,v in t.model.named_parameters()}
  with (out/'steps.jsonl').open('a') as f:f.write(json.dumps(dict(step=i,refs=d['r197_refs'],metrics=metric,gradient_norms=norms,lr=lr,weight_decay=wd,seconds=time.perf_counter()-start),allow_nan=False)+'\n')
 need(s.cursor==count and t.state['global_step_samples']==binding['samples'],'complete optimizer step schedule')
 t.state['tank_r197_binding']=binding
 ck=out/'candidate.ckpt';save_checkpoint(t,ck,'b2c16');again=load_checkpoint(ck,expected_file_sha256=sha(ck),expected_no_lr_warmup=False)
 after=fingerprints(t);need(fingerprints(again)==after and again.state['tank_r197_binding']==binding and before['raw']!=after['raw'],'actual checkpoint restore')
 put(out/'report.json',dict(parent_sha=a['parent_sha'],candidate_sha=sha(ck),before=before,after=after,next_producer_fp=producer(again),binding=binding,steps=count,steps_sha=sha(out/'steps.jsonl'),plan_sha=sha(out/'plan.json'),status='RESEARCH_CHECKPOINT_NOT_STRENGTH_ACCEPTED'))
if __name__=='__main__':
 import sys,torch
 sys.modules['katatank.duel_r197_learner']=sys.modules[__name__]
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--admission',type=Path,required=True);p.add_argument('--expected-sha',required=True);p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
 a.out.mkdir(exist_ok=False);d=load(build(a.out/'writer-native'));td=build_td(a.out/'td-native')
 c=Corpus(a.base,a.admission,a.expected_sha,a.out,d,td);fit(c,a.out)
