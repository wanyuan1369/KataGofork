"""Fixed three fresh B2C16 lineages, pretrained historical own search targets
only, never inherited weights. Original TrainerStep P/V/TD and SGD/SWA.
No Baby or old heldout inputs, offline own-game diagnostics only.
"""
import argparse,collections,hashlib,json,math,re,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r70_fire_coverage import dump,metrics as old_metrics,details,FIRE,sha
from katatank.duel_frontload_course import geom,initial,native,rival
from katatank.duel_provenance import identity
from katatank.nn_features import encode,encode_public,ACTIONS,FEATURE_SCHEMA
from katatank.nn_model import build_model,forward
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.policy_target_schema import validate_targets,INTEGRATED_SCHEMA
from katatank.td_targets import targets,build_td
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
SEEDS=(711228,711229,711230); TRAIN_SEED=7122802; TEST_SEED=7122811; STEPS=192; BLOCK=48; BATCH=8; SWA=96
SCHEDULE=(0,1,2,3,1,2,3,1)
FP='11e69a5006b0953d2e8a4611185aab5c2dcc6a7d0cb720181430079cef452912'
def read(p):return json.loads(p.read_bytes())
def require(x,msg):
 if not x:raise ValueError(msg)
def setup():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
def hash_bytes(b):return hashlib.sha256(b).hexdigest()
def registration(w,out):
 out.mkdir(exist_ok=False);source=identity();require(not source['dirty'] and FEATURE_SCHEMA=='katatank-public-subcell-v2' and source['fire_profile']=='locked-flight-2p-v3','source')
 # R70 exclusion metadata already contains all historical registrations.
 old=read(w/'r70-fire-coverage/registration.json');known=set();refs=[]
 for a in old['exclusions']:
  p=w/a['file'];require(sha(p)==a['sha'],'exclusion input drift');known.update(re.findall(r'[0-9a-f]{64}',p.read_text()));doc=read(p)
  if isinstance(doc,list):known.update(geom(z['map']) for z in doc if isinstance(z,dict) and isinstance(z.get('map'),dict))
  refs.append(a)
 known.update(old['new_map_sha']);require(len(known)>=old['exclusion_token_count'],'prior exclusion coverage')
 rng=np.random.default_rng(TEST_SEED);rows=[]
 for i,d in enumerate((300,420,540)):
  W,H=1728,1152;cx,cy=864.,576.;ang=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(ang),math.sin(ang);nx,ny=-v,u
  vs=[(0,0),(W,0),(W,H),(0,H)];walls=[dict(x1=x,y1=y,x2=X,y2=Y,border=True) for (x,y),(X,Y) in zip(vs,vs[1:]+vs[:1])]
  for sign in (-1,1):
   off=float(rng.integers(120,230));x=cx+sign*nx*off;y=cy+sign*ny*off;length=float(rng.integers(60,140));walls.append(dict(x1=x-u*length/2,y1=y-v*length/2,x2=x+u*length/2,y2=y+v*length/2,border=False))
  for sx,sy in ((1,-1),(-1,1)):
   x=cx+sx*float(rng.integers(400,500));y=cy+sy*float(rng.integers(250,350));walls.append(dict(x1=x,y1=y,x2=x+sx*50,y2=y+sy*60,border=False))
  m=dict(width=W,height=H,outline=[dict(x=x,y=y) for x,y in vs],walls=walls,nodes=[])
  offsets=((.42,-.84),(-.76,.53),(1.12,-.63))[i]
  rows.append(dict(index=i,map=m,map_sha256=geom(m),spawns=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=ang+offsets[0]),dict(x=cx+u*d/2,y=cy+v*d/2,angle=ang+math.pi+offsets[1])],seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,heading_offsets=offsets)))
 gh=[r['map_sha256'] for r in rows];require(len(set(gh))==3 and not set(gh)&known,'known geometry')
 dump(out/'test-maps.json',rows)
 inputs=[]
 for family,who in [('r70-course-fork','fork'),('r67-diverse-selfplay','game')]:
  root=w/family;reg=read(root/'registration.json');rep=read(root/'report.json')
  require(rep['registration_sha']==sha(root/'registration.json'),'report origin')
  for i,j in enumerate(reg.get('jobs',reg.get('plans',[]))):
   p=root/f'{who}-{i}';info=read(p/'result.json');require(info==rep['inputs'][i] and info['both_full_tree_equal'],'known full independent replay')
   require(info['source']['referee_archive']==source['referee_archive'] and info['source']['referee_c']==source['referee_c'] and info['source']['fire_profile']==source['fire_profile'],'referee profile')
   inputs.append(dict(family=family,folder=str(p.relative_to(w)),index=i,geometry=j.get('source_map',j.get('map_sha')),registration_sha=sha(root/'registration.json'),report_sha=sha(root/'report.json'),result_sha=sha(p/'result.json'),data_sha=info['data_sha'],original_trace=info['original_trace'],repeat_trace=info['repeat_trace'],original_npz=info['original_npz'],repeat_npz=info['repeat_npz'],rows=info['rows']))
 require(len(inputs)==4 and len({i['geometry'] for i in inputs})==4 and not set(gh)&{i['geometry'] for i in inputs},'distinct sources')
 diag=[dict(name='r69c-191',path='r69c-bridge-course/course.npz',sha=sha(w/'r69c-bridge-course/course.npz'),size=191),dict(name='r65-historical-61',path='r65-beam-child-course/course.npz',sha=sha(w/'r65-beam-child-course/course.npz'),size=61)]
 dump(out/'registration.json',dict(source=source,feature=FEATURE_SCHEMA,init_seeds=SEEDS,train_seed=TRAIN_SEED,game_seed_root=TEST_SEED,steps=STEPS,block=BLOCK,batch=BATCH,swa_period=SWA,lr_scale=1.0,warmup='original enabled (no_lr_warmup=False; no inherited state)',schedule=SCHEDULE,inputs=inputs,diagnostics=diag,new_maps=gh,new_map_file_sha=sha(out/'test-maps.json'),exclusion_metadata=refs,exclusion_token_count=len(known),scope='fixed historic verified own P/V/TD targets generated by D510; no model weights inherited; R70 course prefix nonlabel; diagnostic direct-action rows excluded from learning although same historical course geometry may overlap fork. 3 new maps x both seats x raw init/learned for every seed; local full native games not official server timing/strong opponent. No post-hoc selection.'))
def load_inputs(w,plan):
 chunks=[];tds=[];facts=[]
 with tempfile.TemporaryDirectory() as temp:
  dll=build_td(temp)
  for ref in plan['inputs']:
   root=w/ref['family'];folder=w/ref['folder'];i=ref['index'];reg=read(root/'registration.json');info=read(folder/'result.json')
   require(sha(root/'registration.json')==ref['registration_sha'] and sha(root/'report.json')==ref['report_sha'] and sha(folder/'result.json')==ref['result_sha'],'frozen source')
   for key,path in [('data_sha','verified.npz'),('original_trace','original/trace.json'),('repeat_trace','repeat/trace.json'),('original_npz','original/learner-view.npz'),('repeat_npz','repeat/learner-view.npz')]:require(sha(folder/path)==ref[key],key)
   require(ref['original_trace']==ref['repeat_trace'] and ref['original_npz']==ref['repeat_npz'],'independent upstream replay identity')
   with np.load(folder/'verified.npz',allow_pickle=False) as z:x={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
   require(x['schema']==INTEGRATED_SCHEMA and x['model_fingerprint']==FP and len(x['seat'])==ref['rows'],'historical generator/schema')
   # Verify archived raw learner view matches verified data, except schema promotion.
   with np.load(folder/'original/learner-view.npz',allow_pickle=False) as y:
    require(set(y.files)==set(x) and all(np.array_equal(y[k],v) for k,v in x.items() if k!='schema'),'learner archive mismatch')
   job=reg.get('jobs',reg.get('plans'))[i];p=job['game'];require(geom(p['map'])==ref['geometry'],'geometry')
   a=initial(p);start=0
   if 'fork_start' in p:
    require(sha(folder/'prefix.json')==job['prefix_sha'],'prefix SHA')
    for tick,acts in read(folder/'prefix.json'):
     require(tick==a.tick and encode(a,job['seat'])[2][ACTIONS.index(acts[job['seat']])] and acts[1-job['seat']]==rival(*a.observation(1-job['seat'])),'fork prefix')
     a.advance(acts)
    start=p['fork_start'];require(a.tick==start and native(a)==job['root_state_sha'],'fork start')
   require(native(a)==x['initial_state_sha256'],'exact initial state')
   v=x['search_visits'];require(len(v)==2*len(x['joint_replay']) and (v>=0).all() and (v[~x['legal']]==0).all() and (v.sum(1)==p['budget']).all(),'legal visits')
   require(np.array_equal(x['seat'],np.tile([0,1],len(x['joint_replay']))),'seat order')
   for j,joint in enumerate(x['joint_replay']):
    rr=2*j;counts=x['root_joint_counts'][x['root_joint_offsets'][j]:x['root_joint_offsets'][j+1]];acts=x['root_joint_actions'][x['root_joint_offsets'][j]:x['root_joint_offsets'][j+1]];require(counts.sum()==p['budget'],'root budget')
    for seat in (0,1):
     e=encode(a,seat);idx=rr+seat;require(x['tick'][idx]==a.tick and all(np.array_equal(x[k][idx],q) for k,q in zip(('spatial','global_input','legal','cell','prep'),e)),'feature replay')
     require(x['chosen'][idx]==joint[seat] and e[2][joint[seat]] and (acts[:,seat]>=0).all() and e[2][acts[:,seat]].all(),'action replay')
     require(np.array_equal(v[idx],np.bincount(acts[:,seat],weights=counts,minlength=v.shape[1])),'joint marginal')
    a.advance([dict(ACTIONS[k]) for k in joint])
   require(a.terminal and native(a)==x['terminal_state_sha256'] and a.tick==x['end_tick'],'terminal replay')
   pts,_=a.scores();require(np.array_equal(x['terminal_points'],np.array([pts[i] for i in (0,1)])),'terminal scores')
   validate_targets(x)
   # Exact origin TD uses relative suffix ticks (all semantic inputs otherwise unchanged).
   td_input=dict(x,tick=x['tick']-start);td=targets(dll,td_input,361)
   require(np.isfinite(td).all() and np.allclose(td.sum(2),1,atol=1e-6,rtol=0),'TD mass')
   if ref['family']=='r70-course-fork':require(hash_bytes(td.tobytes())==read(root/'report.json')['td_sha'][i],'suffix TD byte parity')
   facts.append(dict(**ref,TD_sha=hash_bytes(td.tobytes()),terminal=x['terminal_points'].tolist(),start_tick=start,end_tick=x['end_tick'],multiaction_rows=int(((v>0).sum(1)>1).sum()),fire_visited_rows=int((v[:,FIRE].sum(1)>0).sum()),fire_visits=int(v[:,FIRE].sum()),replayed=True))
   chunks.append(x);tds.append(td);print('VERIFIED',ref['folder'],len(v),flush=True)
 return chunks,tds,facts
def sample_slice(x,ids):
 # Explicit batch view preserves processed policy target schema/terminal seat scores.
 keys=('spatial','global_input','legal','cell','prep','search_visits','seat','target_weights','target_utilities','target_priors','target_normalized','target_int16','target_scales','target_weight_sq','target_utility_sq')
 return {**{k:x[k][ids] for k in keys},**{k:x[k] for k in ('schema','source','terminal_points','target_profile','target_cpuct','target_coverage_profile')}}
def diagnostic(t,rows):
 d=[];t.model.eval()
 for data,ix in rows:
  stats=old_metrics(t,data,ix);capture=[]
  handle=t.model.policy_head.conv2p.register_forward_pre_hook(lambda m,a:capture.append(a[0].detach().cpu().numpy()))
  arrays=[]
  with torch.inference_mode():
   for ii in np.array_split(ix,max(1,math.ceil(len(ix)/16))):
    capture.clear();z,v,_=forward(t.model,*[torch.from_numpy(data[k][ii]) for k in range(5)]);a=capture[0].reshape(len(ii),8,-1);cells=data[3][ii];arrays.extend(a[np.arange(len(ii)),:,cells])
  handle.remove();f=np.asarray(arrays)
  stats.update(channel_positive=(f>0).sum(0).tolist(),channel_min=f.min(0).tolist(),channel_max=f.max(0).tolist(),policy_rank=int(np.linalg.matrix_rank(f.astype(np.float64))),constant_channels=int(np.sum(np.ptp(f,axis=0)==0)))
  d.append(stats)
 return d
def snapshot(t):
 return dict(samples=t.state['global_step_samples'],raw=model_fingerprint(t.model),optimizer=optimizer_digest(t.optimizer.state_dict()),swa=model_fingerprint(t.swa_model),swa_count=int(t.swa_model.n_averaged),swa_accum=t.state['swa_sample_accum'],lrs=[g['lr'] for g in t.optimizer.param_groups])
def train(w,out):
 plan=read(out/'registration.json');require(identity()==plan['source'] and plan['steps']==STEPS,'registration')
 chunks,tds,facts=load_inputs(w,plan);dump(out/'verified-inputs.json',facts)
 dr=[]
 for rr in plan['diagnostics']:
  p=w/rr['path'];require(sha(p)==rr['sha'],'diagnostic SHA')
  with np.load(p,allow_pickle=False) as z:dd=[x.copy() for x in z.values()]
  if rr['size']==191:ii=np.arange(len(dd[5]))
  else:
   mp=read(w/'r65-beam-child-course/maps.json');ids={v['map_sha256'] for v in mp[:2]};ii=np.flatnonzero(np.isin(dd[7],list(ids)))
  require(len(ii)==rr['size'],'diagnostic rows')
  dr.append((dd,ii))
 rng=np.random.default_rng(TRAIN_SEED);orders=[]
 for s in range(STEPS):
  i=SCHEDULE[s%len(SCHEDULE)];x=chunks[i];ids=[]
  for seat in (0,1):ids.extend(rng.choice(np.flatnonzero(x['seat']==seat),BATCH//2,replace=True).tolist())
  orders.append((i,np.array(ids)))
 dump(out/'sample-order.json',[[int(i),ids.tolist()] for i,ids in orders])
 roster={}
 for seed in SEEDS:
  torch.manual_seed(seed);t=TrainerStep(build_model('b2c16'),BATCH,lr_scale=1.0,swa_period=SWA,optimizer_name='SGD')
  require(t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0 and not t.env['no_lr_warmup'],'non-fresh')
  before=snapshot(t);params={k:v.detach().clone() for k,v in t.model.named_parameters()};initialp=out/f'{seed}-init.ckpt';save_checkpoint(t,initialp,'b2c16')
  blocks=[dict(step=0,state=before,diagnostics=diagnostic(t,dr))];logs=[]
  for step,(i,ids) in enumerate(orders,1):
   batch=sample_slice(chunks[i],ids);stats=t.step(batch,tds[i][ids],np.arange(BATCH))
   gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(v>0 for v in gn.values()),'finite gradients')
   logs.append(dict(step=step,source_index=i,rows=ids.tolist(),metrics=stats,gradients=gn))
   if step%BLOCK==0:
    blocks.append(dict(step=step,state=snapshot(t),diagnostics=diagnostic(t,dr),delta={k:float((p.detach()-params[k]).norm()) for k,p in t.model.named_parameters()}));print('BLOCK',seed,step,blocks[-1]['diagnostics'][0]['distinct'],blocks[-1]['diagnostics'][0]['policy_rank'],flush=True)
  require(len(logs)==STEPS and t.state['global_step_samples']==STEPS*BATCH,'exact budget')
  t.state['tank_train_maps']=sorted(ref['geometry'] for ref in plan['inputs']);t.state['tank_fire_profile']='locked-flight-2p-v3'
  p=out/f'{seed}-trained.ckpt';save_checkpoint(t,p,'b2c16');final=snapshot(t);new=load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD',expected_batch=8)
  require(snapshot(new)==final and final['raw']!=before['raw'] and final['optimizer']!=before['optimizer'] and final['swa']!=before['swa'],'full resume')
  report=dict(seed=seed,source=identity(),registration_sha=sha(out/'registration.json'),sample_order_sha=sha(out/'sample-order.json'),input_receipt_sha=sha(out/'verified-inputs.json'),before=before,final=final,blocks=blocks,steps=logs,init_sha=sha(initialp),trained_sha=sha(p),resume_equal=True,source_sample_counts=dict(collections.Counter(i for i,ids in orders)))
  dump(out/f'{seed}-fit.json',report);roster[str(seed)]=dict(init_sha=sha(initialp),trained_sha=sha(p),fit_sha=sha(out/f'{seed}-fit.json'))
 dump(out/'frozen-roster.json',roster)
def evaluate(w,out):
 plan=read(out/'registration.json');require(identity()==plan['source'],'source');roster=read(out/'frozen-roster.json');require(set(roster)==set(map(str,SEEDS)),'all seeds')
 require(sha(out/'test-maps.json')==plan['new_map_file_sha'],'frozen maps');maps=read(out/'test-maps.json');facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp)
  for seed in SEEDS:
   for arm in ('init','trained'):
    cp=out/f'{seed}-{arm}.ckpt';require(sha(cp)==roster[str(seed)][arm+'_sha'],'frozen model');m=load_checkpoint(cp).model.eval()
    for row in maps:
     for seat in (0,1):
      a=initial(row);tape=[];funnel=[];events=[];times=[]
      while not a.terminal:
       start=time.perf_counter_ns();en=encode_public(*a.observation(seat))
       with torch.inference_mode():z,v,_=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])
       logits=z[0,0].cpu().numpy();ix=int(np.argmax(logits));require(en[2][ix],'legal actor');el=np.flatnonzero(en[2]&FIRE).tolist();acts=[None,None];acts[seat]=dict(ACTIONS[ix]);times.append((time.perf_counter_ns()-start)/1e6);acts[1-seat]=rival(*a.observation(1-seat))
       shadow=a.clone();clock,n=physics(shadow,acts,seat);tick=a.tick;ev=oracle.step(a,acts);require(shadow.native_state_bytes()==a.native_state_bytes(),'native state');events+=ev;tape.append([tick,acts]);funnel.append(dict(tick=tick,legal_fire_ids=el,request=bool(FIRE[ix]),emitted=n,action=ix,decision_ms=times[-1]))
      pts,_=a.scores();enemy=[e for e in events if e['victim']==seat and e['owner']!=seat];own=[e for e in events if e['victim']!=seat and e['owner']==seat];selfh=[e for e in events if e['victim']==seat and e['owner']==seat];opp=[e for e in events if e['victim']!=seat and e['owner']!=seat];facts1=dict(seed=seed,arm=arm,map=row['map_sha256'],game_seed=row['seed'],index=row['index'],seat=seat,model_sha=sha(cp),score=float(pts[seat]),terminal=native(a),tick=a.tick,shots=sum(x['emitted'] for x in funnel),hits=len(own),self_hits=len(selfh),enemy_self_hits=len(opp),enemy_hits=len(enemy),first_enemy=min((x['tick'] for x in enemy),default=None),first_own=min((x['tick'] for x in own),default=None),requests=sum(x['request'] for x in funnel),eligible=sum(bool(x['legal_fire_ids']) for x in funnel),storm=int(a.match.S.stormHits[seat]),events=events,decision_ms=dict(zip(('p50','p95','max'),map(float,np.quantile(times,[.5,.95,1])))),valid=max(times)<=100,timeout_ticks=[x['tick'] for x in funnel if x['decision_ms']>100])
      facts1.update(details(facts1,funnel));prefix=f'{seed}-{arm}-{row["index"]}-{seat}';dump(out/(prefix+'-tape.json'),tape);dump(out/(prefix+'-funnel.json'),funnel);facts1['tape_sha']=sha(out/(prefix+'-tape.json'));facts1['funnel_sha']=sha(out/(prefix+'-funnel.json'))
      ar=initial(row);rev=[]
      for tick,acts in tape:
       require(tick==ar.tick and encode(ar,seat)[2][ACTIONS.index(acts[seat])],'replay legality');rev+=oracle.step(ar,acts)
      require(ar.terminal and native(ar)==facts1['terminal'] and rev==events,'replay terminal')
      facts.append(facts1);dump(out/'partial-eval.json',facts);print('TEST',seed,arm,row['index'],seat,facts1['score'],facts1['shots'],facts1['valid'],flush=True)
 require(len(facts)==36,'all keys');dump(out/'report.json',dict(source=identity(),registration_sha=sha(out/'registration.json'),roster_sha=sha(out/'frozen-roster.json'),facts=facts))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train','eval'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=registration,train=train,eval=evaluate)[a.stage](a.workspace,a.out)
