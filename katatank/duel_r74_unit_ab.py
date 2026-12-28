"""R74 single-column legal input units, paired fresh initialization.
Common historical own-search P/V/TD targets, not regenerated new schema.
Training and deployment profile are bound to checkpoint schema.
"""
import argparse,collections,gzip,hashlib,json,math,re,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,snapshot,sample_slice,hash_bytes
from katatank.duel_r71_own_generation import INIT_SHA,INIT_FP,REG_SHA,CORPUS_SHA
from katatank.duel_frontload_course import geom,initial,native,rival
from katatank.duel_provenance import identity
from katatank.nn_features import encode,encode_public,ACTIONS,FEATURE_SCHEMA,FEATURE_PROFILE
from katatank.nn_model import forward,build_model
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.policy_target_schema import validate_targets,INTEGRATED_SCHEMA
from katatank.td_targets import build_td,targets
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_flight_oracle import compiler
from katatank.duel_r70_fire_coverage import FIRE,details,sha
from katatank.duel_safe_fire import point_segment
from katatank.duel_motion_course_pair import arena as r73arena
SEED=711228;TEST_SEED=7422811;STEPS=402;BATCH=8
PROFILES={'raw':'subcell-v2','unit128':'subcell-v2-pickup128'}
ARM=next((k for k,p in PROFILES.items() if p==FEATURE_PROFILE),None)
def tensorhash(m):
 h=hashlib.sha256()
 for k,t in sorted(m.state_dict().items()):
  a=t.detach().cpu().numpy();h.update(k.encode()+str(a.shape).encode()+str(a.dtype).encode()+a.tobytes())
 return h.hexdigest()
def adapt(g):
 a=g.copy()
 if ARM=='unit128':a[...,14]/=128.
 return a
def register(w,out):
 require(ARM=='raw','register in original profile');out.mkdir(exist_ok=False);src=identity();require(not src['dirty'],'clean')
 prior=read(w/'r71-own-generation/registration.json');orig=read(w/'r71-new-search/registration.json');corpus=read(w/'r71-new-search/prefix-4-report.json');require(sha(w/'r71-new-search/registration.json')==REG_SHA and sha(w/'r71-new-search/prefix-4-report.json')==CORPUS_SHA and corpus['count']==4,'frozen sources')
 receipt=w/'r71-isolated-lineage/exclusion-recomputation.json';require(sha(receipt)=='53af8344ff37552ff20d2dc3090c5441e3360f2de0d4b6b8a881efe494b12d17','saved hash-only receipt');old_receipt=read(receipt);known=set(old_receipt['known_tokens']);known_refs={r['file']:r['sha'] for r in old_receipt['refs']};refs=[]
 # Hash-only preregistration metadata. No past evaluation actions or unopened raw maps.
 for ref in orig['excluded_metadata']:
  p=w/ref['file']
  if not p.exists():
   if ref['file']=='r70-fork-update-replay/registration.json':
    p=w/'r70-course-fork/registration.json';require(sha(p)==ref['sha'],'identical restored metadata alias')
   else:
    require(known_refs.get(ref['file'])==ref['sha'],'missing metadata not bound by prior receipt');refs.append(dict(**ref,verification='historical hash-only receipt restored, raw metadata not read'));continue
  require(sha(p)==ref['sha'],'exclusion metadata')
  raw=p.read_text();known.update(re.findall(r'[0-9a-f]{64}',raw));doc=read(p)
  if isinstance(doc,list):known.update(geom(r['map']) for r in doc if isinstance(r,dict) and isinstance(r.get('map'),dict))
  refs.append(dict(**ref,verification='present or exact SHA alias'))
 known.update(prior['test_maps']);known.update(x['map_sha'] for x in prior['train_sources']);known.update(read(w/'r71-isolated-lineage/registration.json')['new_maps'])
 for f in (w/'r73-motion-course/plan.json',w/'r73-response/registration.json',w/'r73-response-retry/registration.json'):
  if f.exists():known.update(re.findall(r'[0-9a-f]{64}',f.read_text()));refs.append(dict(file=str(f.relative_to(w)),sha=sha(f)))
 rng=np.random.default_rng(TEST_SEED);rows=[]
 for i,(d,cover) in enumerate(((124,False),(164,False),(144,True),(188,True),(340,False),(420,False),(480,True),(550,True))):
  compact=i<4;W,H=(432+19*i,352+11*i) if compact else (1728,1152);cx,cy=W/2,H/2;ang=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(ang),math.sin(ang);nx,ny=-v,u
  vs=[(0,0),(W,0),(W,H),(0,H)];walls=[dict(x1=x,y1=y,x2=X,y2=Y,border=True) for (x,y),(X,Y) in zip(vs,vs[1:]+vs[:1])]
  if cover:
   for sign in (-1,1):
    off=float(rng.integers(72,94) if compact else rng.integers(140,245));length=float(rng.integers(55,75) if compact else rng.integers(90,145));px=cx+nx*sign*off+u*23;py=cy+ny*sign*off+v*23;walls.append(dict(x1=px-u*length/2,y1=py-v*length/2,x2=px+u*length/2,y2=py+v*length/2,border=False))
  if not compact:
   for sx,sy in ((1,1),(-1,-1)):
    x=cx+sx*float(rng.integers(390,510));y=cy+sy*float(rng.integers(270,360));walls.append(dict(x1=x,y1=y,x2=x+sx*61,y2=y+sy*49,border=False))
  offsets=((.55,-.73),(-.66,.51),(.87,-.49),(-.95,.68),(.41,-1.04),(-.83,.55),(1.15,-.61),(-.71,.94))[i];m=dict(width=W,height=H,outline=[dict(x=x,y=y) for x,y in vs],walls=walls,nodes=[]);sp=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=ang+offsets[0]),dict(x=cx+u*d/2,y=cy+v*d/2,angle=ang+math.pi+offsets[1])]
  require(all(min(point_segment(q['x'],q['y'],z['x1'],z['y1'],z['x2'],z['y2']) for z in walls)>35 for q in sp),'spawn clearance')
  rows.append(dict(index=i,map=m,map_sha256=geom(m),spawns=sp,seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,compact=compact,cover=cover,heading_offsets=offsets)))
 gh=[x['map_sha256'] for x in rows];require(len(set(gh))==8 and not set(gh)&known,'new maps')
 # Fixed exact previous 402-batch schedule. No target resampling differing by arm.
 order=w/'r71-own-generation/sample-order.json';schedule=read(order);require(len(schedule)==STEPS and all(len(x[1])==BATCH for x in schedule),'old order')
 dump(out/'test-maps.json',rows);dump(out/'sample-order.json',schedule)
 diag=w/'r73-encoding-audit';require(sha(diag/'report.json')=='6f1f08b39a1fd11c2954acd2af410817a6378edf04d3e3fb3d16cbfab04656d6','frozen diagnostic')
 dump(out/'registration.json',dict(source=src,arms=PROFILES,seed=SEED,batch=BATCH,steps=STEPS,lr_scale=1.0,warmup='unchanged actual original train.py default',swa_period=96,prior_sample_order_file_sha=sha(order),sample_order_sha=sha(out/'sample-order.json'),train_sources=prior['train_sources'],search_registration_sha=REG_SHA,search_report_sha=CORPUS_SHA,diagnostic_report_sha=sha(diag/'report.json'),diagnostic_data_sha=sha(diag/'diagnostic-features.npz'),diagnostic_states_sha=sha(diag/'states.json'),map_hashes=gh,test_file_sha=sha(out/'test-maps.json'),test_seed=TEST_SEED,exclusion_count=len(known),excluded_metadata=refs,exclusion_receipt_sha=sha(receipt),units=dict(referee='vendor/referee.c lines467-468: d=hypot(tk->x-pickupX,tk->y-pickupY); d<=pickupContact; original public rules environment.py sets20',representation='existing subcell-v2 relative distance mag(v)=clip(v/128,-4,4); common raw length units, experimental field14 scale20/128; no other semantic change',raw_schema='katatank-public-subcell-v2',new_schema='katatank-public-subcell-v2-pickup128-v1'),scope='two fresh original seed711228 models, same all3188 previously verified old-profile own search labels, exact 402*8 same row IDs; not new-profile MCTS labels. 239 R73 diagnostic rows re-encoded, not trained. Eight new geometries (four compact/four long) both seats all arms initial/trained; no old/ordinary map eval/baby; actual local 100ms per decision incl observation encode forward/action; native compilation and model loading separately timed before game; no official container parity.'))
def load_corpus(w,plan):
 root=w/'r71-new-search';reg=read(root/'registration.json');require(sha(root/'registration.json')==REG_SHA and sha(root/'prefix-4-report.json')==CORPUS_SHA,'source SHA');chunks=[];tds=[];facts=[]
 with tempfile.TemporaryDirectory() as temp:
  dll=build_td(temp)
  for ref,j in zip(plan['train_sources'],reg['plans']):
   p=root/f"game-{j['index']}";r=read(p/'report.json');game=j['game'];require(sha(p/'report.json')==ref['report_sha'] and sha(p/'verified.npz')==ref['data_sha'] and sha(p/'td.npz')==ref['td_sha'] and sha(p/'trace.json.gz')==ref['trace_sha'],'frozen source')
   raw=gzip.decompress((p/'trace.json.gz').read_bytes());require(hash_bytes(raw)==r['raw_trace_sha'],'trace ZIP parity');trace=json.loads(raw);require(trace['plan']==game and trace['model_fingerprint']==INIT_FP,'old-profile label origin')
   with np.load(p/'verified.npz',allow_pickle=False) as z:x={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
   with np.load(p/'learner-view.npz',allow_pickle=False) as z:require(sha(p/'learner-view.npz')==r['learner_sha'] and set(z.files)==set(x) and all(np.array_equal(z[k],v) for k,v in x.items() if k!='schema'),'learner parity')
   require(x['schema']==INTEGRATED_SCHEMA and x['model_fingerprint']==INIT_FP and geom(game['map'])==ref['map_sha'],'archive schema')
   a=initial(game);rb,ch=a.native_state_bytes();require(rb==(p/'initial-native.bin').read_bytes() and list(ch)==read(p/'initial-changes.json') and native(a)==x['initial_state_sha256'],'initial')
   gnew=adapt(x['global_input']);v=x['search_visits']
   require((v>=0).all() and (v[~x['legal']]==0).all() and (v.sum(1)==game['budget']).all(),'valid visits')
   for k,joint in enumerate(x['joint_replay']):
    sl=slice(x['root_joint_offsets'][k],x['root_joint_offsets'][k+1]);acts=x['root_joint_actions'][sl];counts=x['root_joint_counts'][sl];require(sum(counts)==game['budget'],'root budget')
    for seat in (0,1):
     ii=2*k+seat;en=encode(a,seat);require(x['seat'][ii]==seat and x['tick'][ii]==a.tick and all(np.array_equal(x[key][ii],z) for key,z in zip(('spatial','legal','cell','prep'),(en[0],en[2],en[3],en[4]))) and np.array_equal(en[1],gnew[ii]),'single column actual encoder parity')
     require(x['chosen'][ii]==joint[seat] and en[2][joint[seat]] and (acts[:,seat]>=0).all() and en[2][acts[:,seat]].all(),'valid actual actions');require(np.array_equal(v[ii],np.bincount(acts[:,seat],weights=counts,minlength=v.shape[1])),'actual joint marginal')
    a.advance([dict(ACTIONS[k]) for k in joint])
   require(a.terminal and native(a)==x['terminal_state_sha256'] and a.tick==x['end_tick'],'full termination')
   validate_targets(x);td=targets(dll,x,361)
   with np.load(p/'td.npz',allow_pickle=False) as z:require(np.array_equal(td,z['td']),'original TD exact')
   # Value/visits/processed label arrays unchanged, only column14 transforms.
   require(np.array_equal(np.delete(gnew,14,axis=1),np.delete(x['global_input'],14,axis=1)),'other columns bitwise')
   old_values=np.unique(x['global_input'][:,14]).tolist();new_values=np.unique(gnew[:,14]).tolist();x['global_input']=gnew
   facts.append(dict(**ref,old_values14=old_values,new_values14=new_values,bitwise_other_fields=True,raw_fire_visits=int(v[:,FIRE].sum()),raw_fire_rows=int((v[:,FIRE].sum(1)>0).sum()),processed_fire_mass=float(x['target_normalized'][:,FIRE].sum()),processed_fire_argmax_rows=int(FIRE[x['target_normalized'].argmax(1)].sum()),TD_sha=hash_bytes(td.tobytes()),target_SHA=hash_bytes(x['target_normalized'].tobytes()),terminal_scores=x['terminal_points'].tolist()))
   chunks.append(x);tds.append(td);print(ARM,'CORPUS',j['index'],len(x['seat']),new_values,flush=True)
 return chunks,tds,facts
def diag_rows(w,plan):
 root=w/'r73-encoding-audit';rd=read(root/'report.json');meta=read(root/'states.json');require(sha(root/'report.json')==plan['diagnostic_report_sha'] and sha(root/'states.json')==plan['diagnostic_states_sha'] and sha(root/'diagnostic-features.npz')==plan['diagnostic_data_sha'],'R73 diag')
 with np.load(root/'diagnostic-features.npz',allow_pickle=False) as z:ds={k:z[k].copy() for k in z.files}
 ds['global_input']=adapt(ds['global_input']);require(len(meta)==len(ds['cell'])==239,'diagnostic rows')
 pa=read(w/'r73-motion-course/plan.json');wanted=collections.defaultdict(dict)
 for i,m in enumerate(meta):wanted[tuple(m['key'][:4])][m['tick']]=i
 done=set()
 for key,sub in wanted.items():
  gen,j,seat,mode=key;path=w/'r73-motion-course'/gen/f'{j}-{seat}-{mode}.json';a=r73arena(pa['maps'][j]);require(sha(path)==meta[next(iter(sub.values()))]['source_sha'],'tape')
  for tick,acts in read(path)['tape']:
   require(tick==a.tick,'tick')
   if tick in sub:
    i=sub[tick];en=encode(a,seat);require(all(np.array_equal(ds[k][i],v) for k,v in zip(('spatial','global_input','legal','cell','prep'),en)),'re-encoded diagnostic')
    done.add(i)
   a.advance(acts)
 require(len(done)==239,'all diag replay')
 return ds,meta,rd['candidate_pairs']
def diagnostic(m,ds,meta,pairs):
 m.eval();sp,g,l,c,p=[ds[k] for k in ('spatial','global_input','legal','cell','prep')];captures=[];trunk=[];hg=m.policy_head.conv2p.register_forward_pre_hook(lambda m,a:captures.append(a[0].detach().numpy()));ht=m.policy_head.conv1p.register_forward_pre_hook(lambda m,a:trunk.append(a[0].detach().numpy()));ls=[];fs=[];ts=[]
 with torch.no_grad():
  for ids in np.array_split(np.arange(len(c)),math.ceil(len(c)/16)):
   captures.clear();trunk.clear();z,_,_=forward(m,*[torch.from_numpy(x[ids]) for x in (sp,g,l,c,p)]);ls.extend(z[:,0].numpy());fc=captures[0].reshape(len(ids),8,-1);tc=trunk[0].reshape(len(ids),16,-1);fs.extend(fc[np.arange(len(ids)),:,c[ids]]);ts.extend(tc[np.arange(len(ids)),:,c[ids]])
 hg.remove();ht.remove();z=np.array(ls);f=np.array(fs);tc=np.array(ts);a=z.argmax(1);order=[tuple(np.flatnonzero(q)[np.argsort(-v[q],kind='stable')]) for q,v in zip(l,z)];opp=[]
 for i in range(len(meta)):
  for j in range(i):
   if meta[i]['mask']==meta[j]['mask'] and abs(meta[i]['bearing'])>=.18 and abs(meta[j]['bearing'])>=.18 and meta[i]['bearing']*meta[j]['bearing']<0:opp.append((i,j))
 pos=np.array([i for i,t in enumerate(ACTIONS) if not FIRE[i] and t.get('turn',0)>0]);neg=np.array([i for i,t in enumerate(ACTIONS) if not FIRE[i] and t.get('turn',0)<0]);pose=[17,18,19,20,28,31,32,33,38,39,40,41]
 ex=[]
 for i,j in pairs:
  rr=[]
  for q in (i,j):
   a1=torch.from_numpy(sp[q:q+1]).requires_grad_(True);g1=torch.from_numpy(g[q:q+1]).requires_grad_(True);y,_,_=forward(m,a1,g1,torch.from_numpy(l[q:q+1]),torch.from_numpy(c[q:q+1]),torch.from_numpy(p[q:q+1]));margin=y[0,0,pos].max()-y[0,0,neg].max();sv,gv=torch.autograd.grad(margin,(a1,g1));d=gv.detach().numpy()[0];rr.append(dict(index=q,key=meta[q]['key'],bearing=meta[q]['bearing'],action=int(a[q]),turn_margin=float(margin.detach()),relative_pose_grad=d[[28,31,32,33]].tolist(),pose_grad_L2=float(np.linalg.norm(d[pose])),spatial_grad_L2=float(sv.norm()),own_cell=f[q].tolist()))
  ex.append(dict(pair=[i,j],same_action=bool(a[i]==a[j]),same_order=order[i]==order[j],rows=rr))
 w=m.linear_global.weight.detach().numpy();con=g[:,:,None]*w.T[None,:,:];re=f@m.policy_head.conv2p.weight.detach().numpy()[:len(ACTIONS),:,0,0].T;err=float(np.max(abs(z[l]-re[l])));require(err<1e-4,'exact head reconstruction')
 return dict(channels=(f>0).sum(0).tolist(),min=f.min(0).tolist(),max=f.max(0).tolist(),rank=int(np.linalg.matrix_rank(f.astype(np.float64))),trunk_rank=int(np.linalg.matrix_rank(tc.astype(np.float64))),actions=dict(collections.Counter(map(int,a))),max_reconstruct_error=err,opposite_pairs=len(opp),opposite_same_action=sum(int(a[i]==a[j]) for i,j in opp),opposite_same_order=sum(int(order[i]==order[j]) for i,j in opp),field14_median_projection_L2=float(np.median(np.linalg.norm(con[:,14],axis=1))),pose_median_projection_L2=float(np.median(np.linalg.norm(con[:,pose].sum(1),axis=1))),examples=ex,chosen=a.tolist())
def train(w,out):
 plan=read(out/'registration.json');require(identity()==plan['source'] and ARM in PROFILES and plan['steps']==STEPS,'clean plan');folder=out/ARM;folder.mkdir(exist_ok=False)
 chunks,tds,facts=load_corpus(w,plan);dump(folder/'verified-rows.json',facts);ds,meta,pairs=diag_rows(w,plan);torch.manual_seed(SEED);t=TrainerStep(build_model('b2c16'),BATCH,lr_scale=1.0,swa_period=96,optimizer_name='SGD')
 require(t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0,'fresh')
 h0=tensorhash(t.model)
 # In original schema, actual initialized tensor identity matches the older
 # audited reference checkpoint but no model state is copied/loaded.
 if ARM=='raw':require(model_fingerprint(t.model)==INIT_FP,'seed identity')
 before=snapshot(t);p=folder/'init.ckpt';save_checkpoint(t,p,'b2c16');params={k:v.detach().clone() for k,v in t.model.named_parameters()};blocks=[dict(step=0,state=before,diag=diagnostic(t.model,ds,meta,pairs))];logs=[]
 order=read(out/'sample-order.json');require(sha(out/'sample-order.json')==plan['sample_order_sha'] and len(order)==STEPS,'sample order')
 for i,x in enumerate(chunks):require(set(k for j,ids in order if j==i for k in ids)==set(range(len(x['seat']))),'full row coverage')
 for step,(i,ids) in enumerate(order,1):
  ids=np.array(ids);b=sample_slice(chunks[i],ids);met=t.step(b,tds[i][ids],np.arange(BATCH));gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(x>0 for x in gn.values()),'gradients')
  logs.append(dict(step=step,game=i,rows=ids.tolist(),metrics=met,gradient_L2=gn,fire_rows=int((chunks[i]['search_visits'][ids][:,FIRE].sum(1)>0).sum())))
  if step in (96,192,288,384,402):
   blocks.append(dict(step=step,state=snapshot(t),diag=diagnostic(t.model,ds,meta,pairs),parameter_delta={k:float((v.detach()-params[k]).norm()) for k,v in t.model.named_parameters()}));print(ARM,'BLOCK',step,blocks[-1]['diag']['actions'],flush=True)
 require(t.state['global_step_samples']==STEPS*BATCH and len(logs)==STEPS,'full budget')
 t.state['tank_train_maps']=sorted(r['map_sha'] for r in plan['train_sources']);t.state['tank_fire_profile']='locked-flight-2p-v3'
 q=folder/'candidate.ckpt';save_checkpoint(t,q,'b2c16');now=snapshot(t);new=load_checkpoint(q,expected_config='b2c16',expected_optimizer='SGD',expected_batch=8);require(snapshot(new)==now,'resume exact')
 dump(folder/'fit.json',dict(source=identity(),profile=FEATURE_SCHEMA,arm=ARM,init_tensor_sha=h0,init_sha=sha(p),candidate_sha=sha(q),before=before,after=now,registration_sha=sha(out/'registration.json'),order_sha=sha(out/'sample-order.json'),proof_sha=sha(folder/'verified-rows.json'),blocks=blocks,steps=logs,sample_count=STEPS*BATCH,fire_sample_count=sum(r['fire_rows'] for r in logs),full_resume=True))
def eval(w,out):
 plan=read(out/'registration.json');require(identity()==plan['source'] and sha(out/'test-maps.json')==plan['test_file_sha'],'registered')
 mine=out/ARM;other=out/next(x for x in PROFILES if x!=ARM);fit=read(mine/'fit.json');oppfit=read(other/'fit.json');require(fit['init_tensor_sha']==oppfit['init_tensor_sha'] and fit['profile']==FEATURE_SCHEMA and fit['profile']!=oppfit['profile'],'paired init and schema')
 try:load_checkpoint(other/'candidate.ckpt')
 except ValueError as e:reject=str(e)
 else:raise RuntimeError('cross schema checkpoint accepted')
 require('schema' in reject,'specific cross profile negative')
 start=time.perf_counter_ns();compiler();compiler_ms=(time.perf_counter_ns()-start)/1e6
 rows=read(out/'test-maps.json');facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp)
  for stage,cp,digest in [('initial',mine/'init.ckpt',fit['init_sha']),('trained',mine/'candidate.ckpt',fit['candidate_sha'])]:
   require(sha(cp)==digest,'frozen checkpoint');st=time.perf_counter_ns();m=load_checkpoint(cp).model.eval();load_ms=(time.perf_counter_ns()-st)/1e6
   for row in rows:
    for seat in (0,1):
     a=initial(row);tape=[];funnel=[];events=[];times=[]
     while not a.terminal:
      st=time.perf_counter_ns();en=encode_public(*a.observation(seat))
      with torch.inference_mode():z,_,_=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])
      idx=int(z[0,0].argmax());require(en[2][idx],'legal');acts=[None,None];acts[seat]=dict(ACTIONS[idx]);el=np.flatnonzero(en[2]&FIRE).tolist();ms=(time.perf_counter_ns()-st)/1e6;times.append(ms)
      acts[1-seat]=rival(*a.observation(1-seat));shadow=a.clone();_,em=physics(shadow,acts,seat);tick=a.tick;before=a.match.S.tanks[seat].hp;ev=orc.step(a,acts);require(shadow.native_state_bytes()==a.native_state_bytes(),'native oracle');events+=ev;tape.append([tick,acts]);funnel.append(dict(tick=tick,legal_fire_ids=el,request=bool(FIRE[idx]),emitted=em,action=idx,decision_ms=ms,hp_before=float(before),hp_after=float(a.match.S.tanks[seat].hp)))
     pts,_=a.scores();enemy=[e for e in events if e['victim']==seat and e['owner']!=seat];own=[e for e in events if e['victim']!=seat and e['owner']==seat];selfh=[e for e in events if e['victim']==seat and e['owner']==seat];opp=[e for e in events if e['victim']!=seat and e['owner']!=seat];f=dict(arm=ARM,stage=stage,index=row['index'],seat=seat,map=row['map_sha256'],game_seed=row['seed'],stratum=row['stratum'],model_sha=digest,score=float(pts[seat]),terminal=native(a),tick=a.tick,shots=sum(x['emitted'] for x in funnel),hits=len(own),self_hits=len(selfh),enemy_self_hits=len(opp),enemy_hits=len(enemy),first_enemy=min((x['tick'] for x in enemy),default=None),first_damage=min((x['tick'] for x in funnel if x['hp_after']<x['hp_before']),default=None),first_own=min((x['tick'] for x in own),default=None),requests=sum(x['request'] for x in funnel),eligible=sum(bool(x['legal_fire_ids']) for x in funnel),events=events,decision_ms=dict(zip(('p50','p95','max'),map(float,np.quantile(times,[.5,.95,1])))),valid=max(times)<=100,timeout_ticks=[x['tick'] for x in funnel if x['decision_ms']>100],load_ms=load_ms,compiler_ms=compiler_ms)
     f.update(details(f,funnel));pref=f'{stage}-{row["index"]}-{seat}';dump(mine/(pref+'-tape.json'),tape);dump(mine/(pref+'-funnel.json'),funnel);f['tape_sha']=sha(mine/(pref+'-tape.json'));f['funnel_sha']=sha(mine/(pref+'-funnel.json'))
     a=initial(row);ee=[]
     for tick,acts in tape:
      require(tick==a.tick and encode(a,seat)[2][ACTIONS.index(acts[seat])],'actual legality');ee+=orc.step(a,acts)
     require(a.terminal and native(a)==f['terminal'] and ee==events,'actual replay')
     facts.append(f);dump(mine/'partial-eval.json',facts);print(ARM,'EVAL',stage,row['index'],seat,f['score'],f['hits'],f['pre_enemy_certified'],f['valid'],flush=True)
 require(len(facts)==32,'all test instances');dump(mine/'report.json',dict(source=identity(),profile=FEATURE_SCHEMA,fit_sha=sha(mine/'fit.json'),registration_sha=sha(out/'registration.json'),schema_negative=reject,compiler_ms=compiler_ms,facts=facts))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train','eval'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=register,train=train,eval=eval)[a.stage](a.workspace,a.out)
