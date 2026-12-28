"""R70 fixed two-arm course coverage diagnostic; no Baby/old holdout.
True native-C own-game labels, not MCTS. No strength promotion.
"""
import argparse,json,hashlib,tempfile,math,time,re,collections
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from katatank.duel_beam_course import BASE,initial,native,rival
from katatank.duel_provenance import identity
from katatank.nn_features import encode_public,ACTIONS,FEATURE_SCHEMA
from katatank.nn_model import forward
from katatank.trajectory import model_fingerprint
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.duel_2p_pool import sha
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_frontload_course import geom
from katatank.duel_r69c_bridge_course import details
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
STEPS=96;BATCH=8;SEED=70122891;FP='11e69a5006b0953d2e8a4611185aab5c2dcc6a7d0cb720181430079cef452912'
def h(b):return hashlib.sha256(b).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def setup(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(SEED);torch.use_deterministic_algorithms(True)
def register(a):
 w=Path(a.workspace);out=Path(a.out);out.mkdir(exist_ok=False);source=identity();assert not source['dirty'] and FEATURE_SCHEMA=='katatank-public-subcell-v2'
 # Hash-only exclusion from previously registered metadata; never execute or load reserve geometry.
 original=json.loads((w/'r69c-bridge-course/registration.json').read_bytes())
 known=set();refs=[];old_files=set(x['sha'] for x in original['exclusions']);found=set()
 for p in sorted(set(w.glob('*.json'))|set(w.glob('*/*.json'))):
  if not (p.name in ('maps.json','used-maps.json','extra-dev-maps.json','registration.json','train-maps.json') or 'prereg' in p.name):continue
  if p.name.startswith(('fresh-holdout','registered-holdout')) or any(x in str(p).lower() for x in ('sealed','blind')):continue
  raw=p.read_bytes();digest=h(raw);found.add(digest)
  known.update(re.findall(r'[0-9a-f]{64}',raw.decode(errors='ignore')))
  j=json.loads(raw)
  if isinstance(j,list):known.update(geom(r['map']) for r in j if isinstance(r,dict) and isinstance(r.get('map'),dict))
  refs.append(dict(file=str(p.relative_to(w)),sha=digest))
 assert old_files<=found,(old_files-found)
 assert set(original['train']+original['holdout'])<=known and len(known)>=176
 rng=np.random.default_rng(SEED);rows=[]
 for i,d in enumerate((360,440,520)):
  w0,h0=1728,1152;cx,cy=864.,576.;ang=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(ang),math.sin(ang);nx,ny=-v,u
  outline=[dict(x=x,y=y) for x,y in ((0,0),(w0,0),(w0,h0),(0,h0))]
  walls=[dict(x1=x,y1=y,x2=xx,y2=yy,border=True) for (x,y),(xx,yy) in zip([(0,0),(w0,0),(w0,h0),(0,h0)],[(w0,0),(w0,h0),(0,h0),(0,0)])]
  for sign in (-1,1):
   offset=float(rng.integers(130,260));length=float(rng.integers(90,145));xu=cx+0.15*d*u+nx*sign*offset;yu=cy+0.15*d*v+ny*sign*offset
   walls.append(dict(x1=xu-u*length/2,y1=yu-v*length/2,x2=xu+u*length/2,y2=yu+v*length/2,border=False))
  for sx,sy in ((-1,-1),(1,1)):
   x=cx+sx*float(rng.integers(400,500));y=cy+sy*float(rng.integers(290,365));walls.append(dict(x1=x,y1=y,x2=x+sx*50,y2=y+sy*60,border=False))
  m=dict(width=w0,height=h0,outline=outline,walls=walls,nodes=[])
  d0,d1=((.64,-1.08),(-.71,.39),(1.24,-.57))[i]
  row=dict(index=i,map=m,map_sha256=geom(m),split='r70-test',spawns=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=ang+d0),dict(x=cx+u*d/2,y=cy+v*d/2,angle=ang+math.pi+d1)],seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,heading_offsets=[d0,d1]))
  rows.append(row)
 gh=[x['map_sha256'] for x in rows];assert len(set(gh))==3 and not known&set(gh)
 dump(out/'test-maps.json',rows)
 dump(out/'registration.json',dict(source=source,feature=FEATURE_SCHEMA,base_sha=BASE,base_fingerprint=FP,course_sha=sha(Path(a.course)/'course.npz'),original_registration_sha=sha(Path(a.course)/'registration.json'),excluded_prior_source_count=len(old_files),exclusion_token_count=len(known),exclusions=refs,new_map_sha=gh,new_map_file_sha=sha(out/'test-maps.json'),seed=SEED,steps=STEPS,batch=BATCH,arms=['uniform','stratified'],uniform='shuffled full epochs across exact191 rows until768 slots',stratified='each batch 2 fire from shuffled epochs of4,6 nonfire from shuffled epochs of187, shuffled intra-batch',scope='3 new asymmetric-heading open-lane own geometries 360/440/520, both seats, fixed A/A duplicate base and two candidates; no official map, no Baby; raw NN, V3, native local timing includes own public encoder/network not IPC or container parity; hard >100ms invalid, no retries. No tune on tests. Student wins only actual games; course action CE and true terminal value CE, no search votes.'))
def metrics(t,data,idx):
 t.model.eval();targets=np.asarray(data[5][idx]);ls=[];vs=[]
 with torch.inference_mode():
  for ii in np.array_split(np.asarray(idx),max(1,math.ceil(len(idx)/16))):
   z,v,_=forward(t.model,*[torch.from_numpy(data[k][ii]) for k in range(5)]);ls.extend(z[:,0].cpu().numpy());vs.extend(torch.softmax(v,dim=1)[:,0].cpu().numpy())
 l=np.asarray(ls);chosen=l.argmax(1);margin=[]
 for row,target in zip(l,targets):
  alt=row.copy();alt[target]=-np.inf;margin.append(float(row[target]-alt.max()))
 isfire=FIRE[targets];return dict(exact=int((chosen==targets).sum()),distinct=int(len(set(chosen.tolist()))),fire_exact=int(((chosen==targets)&isfire).sum()),fire_chosen=int(FIRE[chosen].sum()),fire_margin=[margin[i] for i in np.flatnonzero(isfire)],fire_rows=[dict(index=int(idx[i]),target=int(targets[i]),choice=int(chosen[i]),margin=margin[i]) for i in np.flatnonzero(isfire)],mean_margin=float(np.mean(margin)),value_win_mean=float(np.mean(vs)),actions=chosen.tolist(),targets=targets.tolist())
def fit(a):
 setup(a);source=identity();root=Path(a.course);out=Path(a.out);plan=json.loads((out/'registration.json').read_bytes());assert source==plan['source'] and plan['steps']==STEPS and plan['batch']==BATCH
 reg=json.load(open(root/'registration.json'));report=json.load(open(root/'report.json'));maps=json.load(open(root/'train-maps.json'))
 if source['dirty'] or FEATURE_SCHEMA!=reg['feature'] or source['fire_profile']!=reg['source']['fire_profile'] or sha(a.checkpoint)!=BASE or not report['fit_allowed'] or sha(root/'registration.json')!=report['registration_sha']:raise ValueError('predeclared course gate')
 t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
 t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never')
 if model_fingerprint(t.model)!=reg['base_fingerprint']:raise ValueError('base')
 data=[x for x in list(np.load(root/'course.npz',allow_pickle=False).values())]
 selected=[];lookup={};positive=[]
 # Re-validate label provenance; exclude any residual opponent self-hit
 # even in an otherwise positive full game. This is a stricter gate, not a rescue.
 for f in report['facts']:
    row=maps[f['index']];seat=f['seat'];p=root/f"{f['index']}-{seat}"/'report.json'
    if sha(p)!=f['report_sha']:raise ValueError('course report')
    g=json.load(open(p))
    if g['positive'] and g['teacher']['enemy_self_hits']==0:lookup[(row['map_sha256'],seat)]=(p.parent,row,g);positive.append((row['map_sha256'],seat))
 groups={}
 for i in range(len(data[5])):
    key=(str(data[7][i]),int(data[8][i]))
    if key in lookup:groups.setdefault(key,[]).append(i)
 # Stronger actual offense gate; never introduce a heldout or additional map.
 if len(groups)<2 or len({k[0] for k in groups})<2 or {k[1] for k in groups}!={0,1}:raise ValueError('positive independent clean wins insufficient')
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp)
  for key,inds in groups.items():
    folder,row,g=lookup[key];p=folder/'teacher.json';b=p.read_bytes()
    if h(b)!=g['teacher']['tape_sha']:raise ValueError('recorded teacher tape')
    tape=json.loads(b);ar=initial(row);events=[];bytick={int(data[9][i]):i for i in inds}
    if len(bytick)!=len(inds):raise ValueError('duplicate label')
    for tick,acts in tape:
      if ar.tick!=tick:raise ValueError('tick')
      if tick in bytick:
        i=bytick[tick];enc=encode_public(*ar.observation(key[1]));target=int(data[5][i])
        if any(not np.array_equal(enc[k],data[k][i]) for k in range(5)) or not enc[2][target] or ACTIONS[target]!=acts[key[1]] or float(data[6][i])!=g['teacher']['score']:raise ValueError('public label mismatch')
        selected.append(i)
      events+=oracle.step(ar,acts)
    if not ar.terminal or native(ar)!=g['teacher']['terminal'] or events!=g['teacher']['events']:raise ValueError('terminal')
 if len(selected)<16:raise ValueError('clean course row gate')

 assert len(selected)==191;assert sha(root/'course.npz')==plan['course_sha'];selected=np.array(sorted(selected));fire=selected[FIRE[data[5][selected]]];move=selected[~FIRE[data[5][selected]]];assert len(fire)==4 and len(move)==187 and t.batch_size==BATCH
 def stream(idx,n,rng):
  return np.concatenate([rng.permutation(idx) for _ in range(math.ceil(n/len(idx)))])[:n]
 from katago.train.trainloop_helpers import clip_gradients_and_record
 frozen={}
 initial_raw=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 for arm in plan['arms']:
  setup_seed=SEED;torch.manual_seed(setup_seed);rng=np.random.default_rng(SEED);t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD');t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never')
  assert model_fingerprint(t.model)==FP
  before=metrics(t,data,selected);initial_samples=t.state['global_step_samples'];first_params={k:p.detach().clone() for k,p in t.model.named_parameters()}
  sched=optimizer_digest(t.optimizer.state_dict());lr=[g['lr'] for g in t.optimizer.param_groups]
  if arm=='uniform':batches=stream(selected,STEPS*BATCH,rng).reshape(STEPS,BATCH)
  else:
   f=stream(fire,2*STEPS,rng).reshape(STEPS,2);m=stream(move,6*STEPS,rng).reshape(STEPS,6);batches=np.array([rng.permutation(np.concatenate([x,y])) for x,y in zip(f,m)])
  assert batches.shape==(STEPS,BATCH) and set(batches.flatten())==set(selected)
  if arm=='stratified':assert np.all(FIRE[data[5][batches]].sum(1)==2)
  logs=[];counts=collections.Counter(batches.flatten().tolist());t.model.train()
  for step,ii in enumerate(batches):
   batch=[torch.from_numpy(data[k][ii]) for k in range(5)];target=torch.from_numpy(data[5][ii]).long();pts=torch.from_numpy(data[6][ii].astype(np.float32))/100;vtarget=torch.stack((pts,1-pts,torch.zeros_like(pts)),1)
   t.optimizer.zero_grad(set_to_none=True);logits,value,_=forward(t.model,*batch)
   pl=F.cross_entropy(logits[:,0],target,reduction='sum');vl=-(F.log_softmax(value,1)*vtarget).sum();loss=.930*pl+.6*vl;assert torch.isfinite(loss);loss.backward()
   gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};assert all(map(math.isfinite,gn.values())) and any(x>0 for x in gn.values())
   cap=2500.*math.sqrt(t.batch_size/256.)/math.sqrt(max(1e-7,t.lr_scale));clip_gradients_and_record(t.model,cap,{},t.batch_size)
   t.optimizer.step();t.state['global_step_samples']+=t.batch_size;t.env['batch_count_this_epoch']=t.state['global_step_samples']//t.batch_size;exec(t.env['schedule_update'],t.env);exec(t.lookahead,t.env)
   if t.swa_model is not None:exec(t.swa_update,t.env)
   logs.append(dict(step=step,indices=ii.tolist(),fire=int(FIRE[data[5][ii]].sum()),policy=float(pl.detach()),value=float(vl.detach()),gradient_l2_by_param=gn,samples=t.state['global_step_samples']))
  assert len(logs)==STEPS and t.state['global_step_samples']==initial_samples+STEPS*BATCH and model_fingerprint(t.model)!=FP
  after=metrics(t,data,selected);params={k:float((p.detach()-first_params[k]).norm()) for k,p in t.model.named_parameters()}
  t.state['tank_train_maps']=sorted(set(t.state.get('tank_train_maps',[]))|{k[0] for k in groups});t.state['tank_fire_profile']='locked-flight-2p-v3'
  p=out/(arm+'.ckpt');save_checkpoint(t,p,'b2c16');raw=torch.load(p,map_location='cpu',weights_only=True);new=load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD')
  new.env['no_lr_warmup']=True;new.env['update_and_return_lr_and_wd']('never')
  resume=dict(raw_model=model_fingerprint(new.model)==model_fingerprint(t.model),swa_model=model_fingerprint(new.swa_model)==model_fingerprint(t.swa_model),optimizer=optimizer_digest(raw['optimizer'])==optimizer_digest(new.optimizer.state_dict()),samples=new.state['global_step_samples'],lrs=[g['lr'] for g in new.optimizer.param_groups],swa_fingerprint=model_fingerprint(new.swa_model));assert resume['raw_model'] and resume['swa_model'] and resume['optimizer'] and resume['samples']==initial_samples+STEPS*BATCH
  rep=dict(source=source,arm=arm,registration_sha=sha(out/'registration.json'),before=before,after=after,initial_optimizer_digest=sched,lrs=lr,initial_samples=initial_samples,sample_counts={str(i):n for i,n in counts.items()},fire_rows=fire.tolist(),fire_samples=sum(counts[int(i)] for i in fire),total_samples=int(batches.size),params_delta_l2=params,steps=logs,checkpoint_sha=sha(p),fingerprint=model_fingerprint(new.model),resume=resume)
  dump(out/(arm+'-fit.json'),rep);frozen[arm]=dict(sha=sha(p),fingerprint=rep['fingerprint'],report_sha=sha(out/(arm+'-fit.json')));print('FIT',arm,'fire',rep['fire_samples'],'exact',after['exact'],'margin',after['fire_margin'],flush=True)
 assert len(frozen)==2;dump(out/'frozen-models.json',frozen)
def evaluate(a):
 setup(a);source=identity();out=Path(a.out);plan=json.loads((out/'registration.json').read_bytes());assert plan['source']==source
 frozen=json.loads((out/'frozen-models.json').read_bytes());assert sha(out/'test-maps.json')==plan['new_map_file_sha']
 maps=json.loads((out/'test-maps.json').read_bytes());assert [r['map_sha256'] for r in maps]==plan['new_map_sha'] and sha(a.checkpoint)==BASE
 facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp)
  for arm,cp in [('base-a',Path(a.checkpoint)),('base-a-repeat',Path(a.checkpoint)),('uniform',out/'uniform.ckpt'),('stratified',out/'stratified.ckpt')]:
   assert (sha(cp)==BASE if arm.startswith('base') else sha(cp)==frozen[arm]['sha']);m=load_checkpoint(cp).model.eval()
   for row in maps:
    for seat in (0,1):
     ar=initial(row);tape=[];funnel=[];events=[];times=[]
     while not ar.terminal:
      start=time.perf_counter_ns();o,c=ar.observation(seat);enc=encode_public(o,c)
      with torch.inference_mode():lg,_,_=forward(m,*[torch.from_numpy(np.stack([v])) for v in enc])
      logits=lg[0,0].cpu().numpy();idx=int(logits.argmax());assert enc[2][idx];eligible=np.flatnonzero(enc[2]&FIRE).tolist()
      margin=float(logits[eligible].max()-logits[enc[2]&~FIRE].max()) if eligible else None
      act=dict(ACTIONS[idx]);elapsed=(time.perf_counter_ns()-start)/1e6;times.append(elapsed)
      acts=[None,None];acts[seat]=act;acts[1-seat]=rival(*ar.observation(1-seat));shadow=ar.clone();clock,n=physics(shadow,acts,seat);tick=ar.tick;ev=orc.step(ar,acts);assert shadow.native_state_bytes()==ar.native_state_bytes();events+=ev
      tape.append([tick,acts]);funnel.append(dict(tick=tick,legal_fire_ids=eligible,request=bool(act.get('fire')),action=idx,emitted=n,events=ev,fire_margin=margin,decision_ms=elapsed))
     pts,_=ar.scores();enemy=[x for x in events if x['victim']==seat and x['owner']!=seat];own=[x for x in events if x['victim']!=seat and x['owner']==seat];selfhit=[x for x in events if x['victim']==seat and x['owner']==seat];oppself=[x for x in events if x['victim']!=seat and x['owner']!=seat];stat=dict(arm=arm,index=row['index'],seat=seat,map=row['map_sha256'],source_model_sha=sha(cp),score=float(pts[seat]),tick=ar.tick,terminal=native(ar),shots=sum(x['emitted'] for x in funnel),hits=len(own),self_hits=len(selfhit),enemy_hits=len(enemy),enemy_self_hits=len(oppself),first_enemy=min((x['tick'] for x in enemy),default=None),first_own=min((x['tick'] for x in own),default=None),storm=int(ar.match.S.stormHits[seat]),eligible=sum(bool(x['legal_fire_ids']) for x in funnel),requests=sum(x['request'] for x in funnel),events=events,decision_ms=dict(zip(('p50','p95','max'),map(float,np.quantile(times,[.5,.95,1])))),timeout_ticks=[x['tick'] for x in funnel if x['decision_ms']>100],valid=max(times)<=100)
     stat.update(details(stat,funnel));prefix=f'{arm}-{row["index"]}-{seat}';dump(out/(prefix+'-tape.json'),tape);dump(out/(prefix+'-funnel.json'),funnel);stat['tape_sha']=sha(out/(prefix+'-tape.json'));stat['funnel_sha']=sha(out/(prefix+'-funnel.json'))
     replay=initial(row);rev=[]
     for tick,acts in tape:
      assert tick==replay.tick and encode_public(*replay.observation(seat))[2][ACTIONS.index(acts[seat])];rev+=orc.step(replay,acts)
     assert replay.terminal and native(replay)==stat['terminal'] and rev==events
     facts.append(stat);print('TEST',arm,row['index'],seat,stat['score'],stat['shots'],stat['pre_enemy_certified'],stat['valid'],flush=True)
     dump(out/'partial-eval.json',facts)
 assert len(facts)==24
 dump(out/'report.json',dict(source=source,registration_sha=sha(out/'registration.json'),frozen_sha=sha(out/'frozen-models.json'),facts=facts))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','fit','eval'));p.add_argument('--workspace',required=True);p.add_argument('--course',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);a=p.parse_args();dict(register=register,fit=fit,eval=evaluate)[a.stage](a)
