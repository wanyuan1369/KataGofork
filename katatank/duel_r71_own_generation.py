"""R71b: same fresh seed 711228, only its four independently collected
legitimate own joint-search games. One full fixed row-coverage epoch with
padding, original warmup, P/V/TD, SGD and SWA. Eight new own-game test maps.
"""
import argparse,collections,gzip,hashlib,json,math,re,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,diagnostic,snapshot,sample_slice,hash_bytes,SEEDS
from katatank.duel_frontload_course import geom,initial,native,rival
from katatank.duel_provenance import identity
from katatank.nn_features import encode,encode_public,ACTIONS,FEATURE_SCHEMA
from katatank.nn_model import forward
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.policy_target_schema import validate_targets,INTEGRATED_SCHEMA
from katatank.td_targets import build_td,targets
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_r70_fire_coverage import FIRE,details,sha
from katatank.duel_safe_fire import point_segment
INIT_SHA='d5a19454b1dd63ad96cd2c784a11505801853024b19add907e73520955e28f66'
INIT_FP='db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5'
REG_SHA='874f09aadfae05527a0877465fae721bc47b27b9b5afceba2cf16d01aaca6547'
CORPUS_SHA='67add78cbe487b8c79ca52d9695a22cd16a3bcdce98a1e4ec969570e14707fa8'
SEED=711228;SCHEDULE_SEED=7122822;TEST_SEED=7122823;STEPS=402;BATCH=8;BLOCKS=(96,192,288,384,402)
def register(w,out):
 out.mkdir(exist_ok=False);src=identity();root=w/'r71-new-search';reg=read(root/'registration.json');report=read(root/'prefix-4-report.json')
 require(not src['dirty'] and src['fire_profile']=='locked-flight-2p-v3' and FEATURE_SCHEMA=='katatank-public-subcell-v2','own source');require(sha(root/'registration.json')==REG_SHA and sha(root/'prefix-4-report.json')==CORPUS_SHA and reg['checkpoint_sha']==INIT_SHA and reg['model_fingerprint']==INIT_FP and report['count']==4,'corpus')
 prior=read(w/'r71-isolated-lineage/registration.json');known=set(prior['new_maps']);refs=reg['excluded_metadata'];train=[r['map_sha'] for r in reg['plans']]
 require(len(train)==4 and len(set(train))==4 and not set(train)&known,'separate new own search vs prior test')
 for ref in refs:
  p=w/ref['file'];require(sha(p)==ref['sha'],'metadata drift')
  known.update(re.findall(r'[0-9a-f]{64}',p.read_text()));j=read(p)
  if isinstance(j,list):known.update(geom(r['map']) for r in j if isinstance(r,dict) and isinstance(r.get('map'),dict))
 known.update(train)
 rng=np.random.default_rng(TEST_SEED);rows=[]
 # Four compact holdouts distinct from training size/geometry and four
 # full-board approach holdouts, two cover/clear in each stratum.
 for i,(d,cover) in enumerate(((126,False),(168,False),(140,True),(182,True),(320,False),(410,False),(470,True),(530,True))):
  compact=i<4;W,H=(390+17*i,330+13*i) if compact else (1728,1152);cx,cy=W/2,H/2
  angle=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(angle),math.sin(angle);nx,ny=-v,u
  vs=[(0,0),(W,0),(W,H),(0,H)];walls=[dict(x1=x,y1=y,x2=X,y2=Y,border=True) for (x,y),(X,Y) in zip(vs,vs[1:]+vs[:1])]
  if cover:
   for sign in (-1,1):
    off=float(rng.integers(65,85) if compact else rng.integers(135,230));length=float(rng.integers(55,75) if compact else rng.integers(90,145));x=cx+nx*sign*off+u*20;y=cy+ny*sign*off+v*20
    walls.append(dict(x1=x-u*length/2,y1=y-v*length/2,x2=x+u*length/2,y2=y+v*length/2,border=False))
  if not compact:
   for sx,sy in ((1,-1),(-1,1)):
    x=cx+sx*float(rng.integers(400,520));y=cy+sy*float(rng.integers(280,360));walls.append(dict(x1=x,y1=y,x2=x+sx*60,y2=y+sy*50,border=False))
  offsets=((.52,-.89),(-.74,.46),(.92,-.55),(-1.04,.72),(.43,-1.1),(-.8,.52),(1.13,-.62),(-.68,.91))[i]
  m=dict(width=W,height=H,outline=[dict(x=x,y=y) for x,y in vs],walls=walls,nodes=[]);sp=[dict(x=cx-u*d/2,y=cy-v*d/2,angle=angle+offsets[0]),dict(x=cx+u*d/2,y=cy+v*d/2,angle=angle+math.pi+offsets[1])]
  require(all(min(point_segment(t['x'],t['y'],z['x1'],z['y1'],z['x2'],z['y2']) for z in walls)>35 for t in sp),'initial clearance')
  rows.append(dict(index=i,map=m,map_sha256=geom(m),spawns=sp,seed=int(rng.integers(1,2**31)),stratum=dict(distance=d,cover=cover,compact=compact,heading_offsets=offsets)))
 gh=[r['map_sha256'] for r in rows];require(len(set(gh))==8 and not set(gh)&known,'new test geometry')
 sources=[]
 for j in reg['plans']:
  p=root/f"game-{j['index']}";r=read(p/'report.json')
  require(r['registration_sha']==REG_SHA and r['checkpoint_sha']==INIT_SHA and r['map_sha']==j['map_sha'],'row origin')
  sources.append(dict(index=j['index'],map_sha=j['map_sha'],rows=r['rows'],report_sha=sha(p/'report.json'),data_sha=r['verified_sha'],td_sha=r['td_sha'],trace_sha=r['trace_gzip_sha']))
 require(sum(x['rows'] for x in sources)==3188,'source rows total')
 dump(out/'test-maps.json',rows)
 dump(out/'registration.json',dict(source=src,feature=FEATURE_SCHEMA,init_sha=INIT_SHA,init_fingerprint=INIT_FP,seed=SEED,train_schedule_seed=SCHEDULE_SEED,test_seed=TEST_SEED,steps=STEPS,batch=BATCH,blocks=BLOCKS,scope='same seed711228 exact zero-sample initializer, original warmup, original P/V/TD processed LCB, one complete 3188-row epoch plus28 fixed padding, by game and seat. Four own-search sources 4 playout depth1 not inherited D510. 8 new pure own game maps (4 compact,4 long) x both seats x frozen initial/trained raw. First-injury V3 windows and movement range reported; no Baby/ordinary maps/old holdouts, no server deadline equivalence.',train_sources=sources,search_registration_sha=REG_SHA,search_artifact_sha=CORPUS_SHA,excluded_prior_test=prior['new_maps'],exclusion_tokens=len(known),test_maps=gh,test_file_sha=sha(out/'test-maps.json'),diagnostics=prior['diagnostics']))
def verify(w,plan):
 root=w/'r71-new-search';reg=read(root/'registration.json');require(sha(root/'registration.json')==REG_SHA and sha(root/'prefix-4-report.json')==CORPUS_SHA,'source SHA')
 chunks=[];tds=[];proof=[]
 with tempfile.TemporaryDirectory() as temp:
  dll=build_td(temp)
  for ref,j in zip(plan['train_sources'],reg['plans']):
   p=root/f"game-{j['index']}";r=read(p/'report.json');g=j['game'];require(sha(p/'report.json')==ref['report_sha'] and sha(p/'verified.npz')==ref['data_sha'] and sha(p/'td.npz')==ref['td_sha'] and sha(p/'trace.json.gz')==ref['trace_sha'],'frozen row proof')
   raw=gzip.decompress((p/'trace.json.gz').read_bytes());require(hash_bytes(raw)==r['raw_trace_sha'],'gzip parity')
   trace=json.loads(raw);require(trace['plan']==g and trace['model_fingerprint']==INIT_FP,'trace origin')
   with np.load(p/'verified.npz',allow_pickle=False) as z:x={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
   with np.load(p/'learner-view.npz',allow_pickle=False) as z:require(sha(p/'learner-view.npz')==r['learner_sha'] and set(z.files)==set(x) and all(np.array_equal(z[k],v) for k,v in x.items() if k!='schema'),'learner parity')
   require(x['schema']==INTEGRATED_SCHEMA and x['model_fingerprint']==INIT_FP and geom(g['map'])==ref['map_sha'] and len(x['seat'])==ref['rows'],'schema')
   a=initial(g);rb,ch=a.native_state_bytes();require(rb==(p/'initial-native.bin').read_bytes() and list(ch)==read(p/'initial-changes.json') and native(a)==x['initial_state_sha256'],'native root')
   v=x['search_visits'];require((v>=0).all() and (v[~x['legal']]==0).all() and (v.sum(1)==4).all(),'legal raw search visits')
   for k,joint in enumerate(x['joint_replay']):
    sl=slice(x['root_joint_offsets'][k],x['root_joint_offsets'][k+1]);acts=x['root_joint_actions'][sl];counts=x['root_joint_counts'][sl];require(sum(counts)==4,'root budget')
    for s in (0,1):
     ii=2*k+s;en=encode(a,s);require(x['seat'][ii]==s and x['tick'][ii]==a.tick and all(np.array_equal(x[key][ii],z) for key,z in zip(('spatial','global_input','legal','cell','prep'),en)),'native public features')
     require(x['chosen'][ii]==joint[s] and en[2][joint[s]] and (acts[:,s]>=0).all() and en[2][acts[:,s]].all(),'valid actions')
     require(np.array_equal(v[ii],np.bincount(acts[:,s],weights=counts,minlength=v.shape[1])),'joint marginal')
    a.advance([dict(ACTIONS[k]) for k in joint])
   require(a.terminal and native(a)==x['terminal_state_sha256'] and a.tick==x['end_tick'],'actual natural termination');pts,_=a.scores();require(np.array_equal(x['terminal_points'],np.array([pts[s] for s in (0,1)])),'actual terminal score')
   validate_targets(x);td=targets(dll,x,361)
   with np.load(p/'td.npz',allow_pickle=False) as z:require(np.array_equal(z['td'],td),'exact original TD parity')
   proof.append(dict(**ref,origin_fingerprint=INIT_FP,terminal=x['terminal_points'].tolist(),terminal_tick=x['end_tick'],fire_visit_rows=int((v[:,FIRE].sum(1)>0).sum()),fire_visits=int(v[:,FIRE].sum()),validated_td_sha=hash_bytes(td.tobytes()),local_native_replay=True,independent_tree_rerun_roots=r['independent_tree_rerun_roots'],actual_nn_roots=r['actual_nn_roots'],firestats=r['firestats']))
   chunks.append(x);tds.append(td);print('OWN_DATA_VERIFIED',ref['index'],len(v),flush=True)
 return chunks,tds,proof
def train(w,out):
 plan=read(out/'registration.json');require(identity()==plan['source'] and plan['steps']==STEPS,'registration');chunks,tds,proof=verify(w,plan);dump(out/'verified-inputs.json',proof)
 cp=w/'r71-isolated-lineage/711228-init.ckpt';require(sha(cp)==INIT_SHA,'init')
 t=load_checkpoint(cp,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD');require(model_fingerprint(t.model)==INIT_FP and t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0 and not t.env['no_lr_warmup'],'fresh')
 before=snapshot(t);params={k:v.detach().clone() for k,v in t.model.named_parameters()};rng=np.random.default_rng(SCHEDULE_SEED);orders=[]
 for i,x in enumerate(chunks):
  ss=[rng.permutation(np.flatnonzero(x['seat']==s)) for s in (0,1)];n=len(ss[0]);require(n==len(ss[1]),'seat symmetry')
  # All raw rows seen. Only pad the final group by the earliest permutation entries, deterministic.
  seq=[np.resize(a,math.ceil(n/4)*4) for a in ss]
  for k in range(0,len(seq[0]),4):orders.append((i,np.concatenate([s[k:k+4] for s in seq])))
 require(len(orders)==399,'exact full first epoch')
 for i in (0,1,2):orders.append((i,np.concatenate([rng.choice(np.flatnonzero(chunks[i]['seat']==s),4,replace=False) for s in (0,1)])))
 orders=[orders[i] for i in rng.permutation(len(orders))];require(len(orders)==STEPS,'budget')
 for i,x in enumerate(chunks):require(set(np.concatenate([ix for j,ix in orders if j==i]))==set(range(len(x['seat']))),'all rows visited')
 dump(out/'sample-order.json',[[j,ix.tolist()] for j,ix in orders])
 dr=[]
 for rr in plan['diagnostics']:
  p=w/rr['path'];require(sha(p)==rr['sha'],'diagnostic SHA')
  with np.load(p,allow_pickle=False) as z:dd=[x.copy() for x in z.values()]
  if rr['size']==191:ii=np.arange(len(dd[5]))
  else:
   ids={r['map_sha256'] for r in read(w/'r65-beam-child-course/maps.json')[:2]};ii=np.flatnonzero(np.isin(dd[7],list(ids)))
  require(len(ii)==rr['size'],'diag size');dr.append((dd,ii))
 blocks=[dict(step=0,state=before,diagnostics=diagnostic(t,dr))];logs=[]
 for step,(i,ix) in enumerate(orders,1):
  b=sample_slice(chunks[i],ix);result=t.step(b,tds[i][ix],np.arange(BATCH));gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(v>0 for v in gn.values()),'gradient')
  logs.append(dict(step=step,source_idx=i,rows=ix.tolist(),fire_visit_rows=int((chunks[i]['search_visits'][ix][:,FIRE].sum(1)>0).sum()),metrics=result,gradients=gn))
  if step in BLOCKS:blocks.append(dict(step=step,state=snapshot(t),diagnostics=diagnostic(t,dr),param_delta={k:float((p.detach()-params[k]).norm()) for k,p in t.model.named_parameters()}));print('OWN_BLOCK',step,blocks[-1]['diagnostics'][0]['policy_rank'],blocks[-1]['diagnostics'][0]['distinct'],flush=True)
 require(t.state['global_step_samples']==STEPS*BATCH and len(logs)==STEPS,'exact steps')
 t.state['tank_train_maps']=sorted(ref['map_sha'] for ref in plan['train_sources']);t.state['tank_fire_profile']='locked-flight-2p-v3'
 p=out/'candidate.ckpt';save_checkpoint(t,p,'b2c16');after=snapshot(t);again=load_checkpoint(p,expected_config='b2c16',expected_optimizer='SGD',expected_batch=8);require(snapshot(again)==after and after['raw']!=before['raw'] and after['optimizer']!=before['optimizer'] and after['swa']!=before['swa'],'resume identity')
 dump(out/'fit.json',dict(source=identity(),registration_sha=sha(out/'registration.json'),input_sha=sha(out/'verified-inputs.json'),sample_order_sha=sha(out/'sample-order.json'),before=before,after=after,blocks=blocks,steps=logs,checkpoint_sha=sha(p),init_sha=INIT_SHA,resume_equal=True,actual_samples=STEPS*BATCH,actual_fire_visit_samples=sum(x['fire_visit_rows'] for x in logs),known_unique_rows=sum(len(x['seat']) for x in chunks)))
def eval(w,out):
 plan=read(out/'registration.json');rep=read(out/'fit.json');require(identity()==plan['source'] and sha(out/'registration.json')==rep['registration_sha'] and sha(out/'test-maps.json')==plan['test_file_sha'],'frozen eval')
 rows=read(out/'test-maps.json');facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp)
  for arm,cp,digest in [('init',w/'r71-isolated-lineage/711228-init.ckpt',INIT_SHA),('trained',out/'candidate.ckpt',rep['checkpoint_sha'])]:
   require(sha(cp)==digest,'model SHA');m=load_checkpoint(cp).model.eval()
   for row in rows:
    for seat in (0,1):
     a=initial(row);tape=[];funn=[];events=[];times=[]
     while not a.terminal:
      st=time.perf_counter_ns();o,c=a.observation(seat);en=encode_public(o,c)
      with torch.inference_mode():lg,vl,_=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])
      ix=int(lg[0,0].argmax());require(en[2][ix],'public legal');acts=[None,None];acts[seat]=dict(ACTIONS[ix]);el=np.flatnonzero(en[2]&FIRE).tolist();times.append((time.perf_counter_ns()-st)/1e6)
      acts[1-seat]=rival(*a.observation(1-seat));shadow=a.clone();clock,n=physics(shadow,acts,seat);tick=a.tick
      # Public physical distance is a descriptive movement signal only.
      selft=a.match.S.tanks[seat];other=a.match.S.tanks[1-seat];distance=math.hypot(float(selft.x)-float(other.x),float(selft.y)-float(other.y))
      ev=orc.step(a,acts);require(shadow.native_state_bytes()==a.native_state_bytes(),'oracle state');events+=ev;tape.append([tick,acts]);funn.append(dict(tick=tick,legal_fire_ids=el,request=bool(FIRE[ix]),emitted=n,action=ix,decision_ms=times[-1],distance=distance))
     pts,_=a.scores();enemy=[e for e in events if e['victim']==seat and e['owner']!=seat];own=[e for e in events if e['victim']!=seat and e['owner']==seat];selfh=[e for e in events if e['victim']==seat and e['owner']==seat];opp=[e for e in events if e['victim']!=seat and e['owner']!=seat]
     f=dict(arm=arm,index=row['index'],seat=seat,map=row['map_sha256'],game_seed=row['seed'],stratum=row['stratum'],model_sha=digest,score=float(pts[seat]),terminal=native(a),tick=a.tick,shots=sum(x['emitted'] for x in funn),hits=len(own),self_hits=len(selfh),enemy_self_hits=len(opp),enemy_hits=len(enemy),first_enemy=min((x['tick'] for x in enemy),default=None),first_own=min((x['tick'] for x in own),default=None),requests=sum(x['request'] for x in funn),eligible=sum(bool(x['legal_fire_ids']) for x in funn),storm=int(a.match.S.stormHits[seat]),events=events,decision_ms=dict(zip(('p50','p95','max'),map(float,np.quantile(times,[.5,.95,1])))),valid=max(times)<=100,timeout_ticks=[x['tick'] for x in funn if x['decision_ms']>100])
     f.update(details(f,funn));before=[x['distance'] for x in funn if x['tick']>=60 and (f['first_enemy'] is None or x['tick']<=f['first_enemy'])];f['pre_enemy_min_range']=min(before) if before else None
     pref=f'{arm}-{row["index"]}-{seat}';dump(out/(pref+'-tape.json'),tape);dump(out/(pref+'-funnel.json'),funn);f['tape_sha']=sha(out/(pref+'-tape.json'));f['funnel_sha']=sha(out/(pref+'-funnel.json'))
     ar=initial(row);rev=[]
     for tick,acts in tape:
      require(tick==ar.tick and encode(ar,seat)[2][ACTIONS.index(acts[seat])],'replay legal');rev+=orc.step(ar,acts)
     require(ar.terminal and native(ar)==f['terminal'] and rev==events,'replay outcome')
     facts.append(f);dump(out/'partial-eval.json',facts);print('OWN_TEST',arm,row['index'],seat,f['score'],f['shots'],f['hits'],f['pre_enemy_certified'],f['valid'],flush=True)
 require(len(facts)==32,'all 8*2*2 matches');dump(out/'report.json',dict(source=identity(),registration_sha=sha(out/'registration.json'),fit_sha=sha(out/'fit.json'),facts=facts))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','train','eval'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();dict(register=register,train=train,eval=eval)[a.stage](a.workspace,a.out)
