"""Read-only diagnostic on frozen R73 virtual-game tapes.
No training, no output policy changes, no search labels, no new games."""
import argparse,collections,hashlib,json,math,tempfile,itertools
from pathlib import Path
import numpy as np,torch
from katatank.duel_motion_course_pair import arena,sha,FIRE
from katatank.duel_dynamic_course import nsha,Teacher,public_pair,delta
from katatank.duel_event_oracle import Oracle
from katatank.duel_provenance import identity
from katatank.nn_features import ACTIONS,encode_public,action_id,FEATURE_SCHEMA
from katatank.nn_model import forward
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
H=lambda b:hashlib.sha256(b).hexdigest()
def dump(p,z):p.write_text(json.dumps(z,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__))))
def read(p):return json.loads(p.read_bytes())
def sig(v):return H(b''.join(np.asarray(x).tobytes() for x in v))
def main(w,out):
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 root=w/'r73-motion-course';plan=read(root/'plan.json');rep=read(root/'report.json');assert rep['plan_sha']==sha(root/'plan.json') and identity()==plan['source'] and FEATURE_SCHEMA=='katatank-public-subcell-v2'
 paths={'init':w/'r71-isolated-lineage/711228-init.ckpt','historical':w/'r71-isolated-lineage/711228-trained.ckpt','own':w/'r71-own-generation/candidate.ckpt'}
 assert sha(paths['init'])==plan['models']['initial'] and sha(paths['own'])==plan['models']['trained']
 models={k:load_checkpoint(v).model.eval() for k,v in paths.items()}
 sp=[];gg=[];legal=[];cells=[];obsrows=[];facts=[];all_count=0;teachers=Teacher()
 with tempfile.TemporaryDirectory() as temp:
  oracle=Oracle(temp)
  for fact in rep['facts']:
   gen=fact['generation'];seat=fact['seat'];row=plan['maps'][fact['index']];p=root/gen/f"{fact['index']}-{seat}-{fact['mode']}.json"
   assert sha(p)==fact['data_sha'];j=read(p);rr={x[0]:x for x in j['rows']};a=arena(row);events=[];n=0;first=None
   m=models['init' if gen=='initial' else 'own']
   for tick,acts in j['tape']:
    assert tick==a.tick;before=a.match.S.tanks[seat].hp
    if tick>=60:
     o,c=a.observation(seat);f=encode_public(o,c);record=rr[tick];ix=record[1];ex=record[2]
     with torch.no_grad():z,v,_=forward(m,*[torch.from_numpy(np.stack([k])) for k in f]);p0=torch.softmax(z[0,0],dim=0).cpu().numpy()
     assert int(p0.argmax())==ix and f[2][ex] and ex==ACTIONS.index(acts[seat]) and int((f[2]&FIRE).sum())==record[3] and int(first is None)==record[4] and abs(float(p0[FIRE].sum())-record[6])<1e-6
     all_count+=1
     if first is None and not FIRE[ix] and not any(b['ownerId']==o['self']['id'] for b in o['bullets']):
      me,en=public_pair(o);dist=math.hypot(en['x']-me['x'],en['y']-me['y']);bearing=delta(math.atan2(en['y']-me['y'],en['x']-me['x']),me['angle'])
      ownteacher=dict(teachers.choose(o,c));ownteacher['fire']=False;ti=action_id(ownteacher,False)
      if f[2][ti]:
       sp.append(f[0]);gg.append(f[1]);legal.append(f[2]);cells.append(f[3])
       obsrows.append(dict(gen=gen,index=row['index'],seat=seat,mode=fact['mode'],tick=tick,raw=ix,executed=ex,teacher=ti,bearing=bearing,range=dist,own_pose=[me['x'],me['y'],me['angle']],enemy_pose=[en['x'],en['y'],en['angle']],bullets=len(o['bullets']),fire_window=bool((f[2]&FIRE).any()),mask=sig([f[2]]),raster_mask=sig([f[0],f[2],f[3]]),full=sig(f),source_sha=fact['data_sha'],key=[gen,row['index'],seat,fact['mode'],tick]))
       n+=1
    ev=oracle.step(a,acts);events+=ev
    if tick>=60 and first is None and a.match.S.tanks[seat].hp<before:first=tick
   assert a.terminal and nsha(a)==fact['terminal_sha'] and events==j['events'] and first==fact['first_damage_tick']
   facts.append(dict(key=[gen,row['index'],seat,fact['mode']],data_sha=fact['data_sha'],selected=n))
 sp=np.stack(sp);glob=np.stack(gg);legal=np.stack(legal);cells=np.array(cells);N=len(cells);prep=np.zeros(N,dtype=bool)
 # Dedup identical encoded records before every diagnostic aggregate; report duplicate tape keys separately.
 seen={};ii=[]
 for i,o in enumerate(obsrows):
  if o['full'] not in seen:seen[o['full']]=i;ii.append(i)
 ii=np.array(ii);s=sp[ii];g=glob[ii];l=legal[ii];c=cells[ii];os=[obsrows[i] for i in ii]
 assert np.all([x['fire_window']==bool(y[FIRE].any()) for x,y in zip(os,l)])
 # A strong alias would need identical full input yet materially conflicting
 # measured public heading or old deterministic motion recommendation.
 full_groups=collections.defaultdict(list)
 for i,o in enumerate(obsrows):full_groups[o['full']].append(i)
 exact_conflicting=[]
 for ids in full_groups.values():
  for a,b in itertools.combinations(ids,2):
   x,y=obsrows[a],obsrows[b]
   if abs(delta(x['bearing'],y['bearing']))>.1 or x['teacher']!=y['teacher']:
    exact_conflicting.append([a,b])
 # Mirror-like state families: both signs, same legal mask; same raster
 # additionally demonstrates information is exclusively in global channel.
 def sign(x):return int(np.sign(x)) if abs(x)>=.18 else 0
 def turn(k):return ACTIONS[k].get('turn',0)
 def move(k):return ACTIONS[k].get('move',0)
 def is_conflict(a,b):return sign(os[a]['bearing'])*sign(os[b]['bearing'])==-1
 opp=[];raster=[]
 groups=collections.defaultdict(list)
 for k,o in enumerate(os):groups[o['mask']].append(k)
 for ids in groups.values():
  for a,b in itertools.combinations(ids,2):
   if is_conflict(a,b):
    opp.append([a,b])
    if os[a]['raster_mask']==os[b]['raster_mask']:raster.append([a,b])
 # Choose one fixed actual pair per map if possible, with same spatial/mask,
 # then same legal mask fallback; rank by angular difference only, not model.
 candidates=[]
 for k in range(4):
  ps=[(a,b) for a,b in raster if os[a]['index']==os[b]['index']==k] or [(a,b) for a,b in opp if os[a]['index']==os[b]['index']==k]
  if ps:
   a,b=max(ps,key=lambda q:abs(delta(os[q[0]]['bearing'],os[q[1]]['bearing'])))
   candidates.append([a,b])
 # Actual pure and motion differences from same map and same generation,
 # use all data only as diagnostics (not loss optimization).
 report=dict(source=identity(),plan_sha=sha(root/'plan.json'),report_sha=sha(root/'report.json'),facts=facts,models={k:dict(file=str(paths[k].relative_to(w)),sha=sha(paths[k]),fingerprint=model_fingerprint(m)) for k,m in models.items()},all_replayed_battle_decisions=all_count,eligible_before_damage=N,unique_encoded=len(ii),full_conflict_pairs=exact_conflicting,opposite_bearing_same_mask_pairs=len(opp),opposite_bearing_same_raster_and_mask_pairs=len(raster),pose_fields='own and enemy XY, cos/sin angles in global input; relative signed dx/dy at 28/31 and sin/cos heading delta at32/33 (clipped range >512); public wall/pickup raster and bullet aggregation are lossy; these actual R73 examples do not prove general injectivity',scope='offline diagnostic on previously observed pure and motion tapes, before first damage, no own active projectile, non-firing recorded model action. All state and label provenance replayed. Teacher direction and bearing are descriptive geometric references, NOT MCTS visits or proven best actions. New test maps not touched; no training/optimization/actual deployment intervention or claims.')
 # Input data summaries; no need persist full raster for all, replay source.
 dump(out/'states.json',os)
 np.savez_compressed(out/'diagnostic-features.npz',spatial=s,global_input=g,legal=l,cell=c,prep=np.zeros(len(c),bool))
 POS=np.array([i for i,a in enumerate(ACTIONS) if not FIRE[i] and a.get('turn',0)>0]);NEG=np.array([i for i,a in enumerate(ACTIONS) if not FIRE[i] and a.get('turn',0)<0])
 FWD=np.array([i for i,a in enumerate(ACTIONS) if not FIRE[i] and a.get('move',0)>0]);REV=np.array([i for i,a in enumerate(ACTIONS) if not FIRE[i] and a.get('move',0)<0])
 mdata={}
 for name,model in models.items():
  captures=[];trunk=[];hg=model.policy_head.conv2p.register_forward_pre_hook(lambda m,a:captures.append(a[0].detach().cpu().numpy()))
  ht=model.policy_head.conv1p.register_forward_pre_hook(lambda m,a:trunk.append(a[0].detach().cpu().numpy()))
  outz=[];feat=[];tr=[]
  with torch.inference_mode():
   for ids in np.array_split(np.arange(len(c)),max(1,math.ceil(len(c)/16))):
    captures.clear();trunk.clear();z,v,_=forward(model,*[torch.from_numpy(np.stack([q[i] for i in ids])) for q in (s,g,l,c,np.zeros(len(c),bool))]);outz.extend(z[:,0].numpy())
    fc=captures[0].reshape(len(ids),8,-1);tc=trunk[0].reshape(len(ids),16,-1);feat.extend(fc[np.arange(len(ids)),:,c[ids]]);tr.extend(tc[np.arange(len(ids)),:,c[ids]])
  hg.remove();ht.remove();z=np.asarray(outz);f=np.asarray(feat);tc=np.asarray(tr);action=z.argmax(1)
  weight=model.policy_head.conv2p.weight.detach().numpy()[:len(ACTIONS),:,0,0];pred=f@weight.T
  maxerr=float(np.max(abs(z[l]-pred[l])));assert maxerr<1e-4
  ordering=[tuple(np.flatnonzero(q)[np.argsort(-v[q],kind='stable')]) for q,v in zip(l,z)]
  turnmargin=[float(z[i,POS[l[i,POS]]].max()-z[i,NEG[l[i,NEG]]].max()) for i in range(len(c))]
  movemargin=[float(z[i,FWD[l[i,FWD]]].max()-z[i,REV[l[i,REV]]].max()) for i in range(len(c))]
  # Dominance of unchanged scalar global input by exact affine projection.
  gw=model.linear_global.weight.detach().numpy();contrib=g[:,:,None]*gw.T[None,:,:];num=np.linalg.norm(contrib,axis=2)
  # All examples: show constant and relative pose influence, then exact
  # input-space sensitivity for fixed opposite-bearing pair examples.
  pose=[17,18,19,20,28,31,32,33,38,39,40,41]
  field14=dict(unique_values=np.unique(g[:,14]).tolist(),median_L2=float(np.median(num[:,14])),median_pose_sum_L2=float(np.median(np.linalg.norm(contrib[:,pose].sum(1),axis=1))),median_total_global_L2=float(np.median(np.linalg.norm(contrib.sum(1),axis=1))),top_fields=[dict(field=int(k),median_L2=float(np.median(num[:,k]))) for k in np.argsort(-np.median(num,axis=0))[:10]])
  per=[]
  for a,b in candidates:
   zz=[]
   for q in (a,b):
    inp=torch.from_numpy(s[q:q+1]).requires_grad_(True);gi=torch.from_numpy(g[q:q+1]).requires_grad_(True);li=torch.from_numpy(l[q:q+1]);ci=torch.from_numpy(c[q:q+1]);pi=torch.zeros(1,dtype=torch.bool)
    y,_,_=forward(model,inp,gi,li,ci,pi);p=y[0,0,POS].max();n=y[0,0,NEG].max();mg=p-n;spg,ggg=torch.autograd.grad(mg,(inp,gi));d=ggg.detach().numpy()[0]
    # Actual network derivative at a recorded feature vector, not a policy action.
    zz.append(dict(state=q,action=int(action[q]),legal_order=list(map(int,ordering[q])),turn_margin=turnmargin[q],forward_reverse_margin=movemargin[q],own_cell_readout=f[q].tolist(),global_gradient_l2=float(np.linalg.norm(d)),pose_gradient_l2=float(np.linalg.norm(d[pose])),relative_pose_gradient=d[[28,31,32,33]].tolist(),own_heading_gradient=d[[19,20]].tolist(),spatial_gradient_l2=float(spg.norm()),bearing_sign=int(sign(os[q]['bearing'])),teacher_turn=turn(os[q]['teacher'])))
   per.append(dict(pair=[a,b],same_raster=os[a]['raster_mask']==os[b]['raster_mask'],same_full=os[a]['full']==os[b]['full'],global_difference_l2=float(np.linalg.norm(g[a]-g[b])),relative_pose_a=g[a,[28,31,32,33]].tolist(),relative_pose_b=g[b,[28,31,32,33]].tolist(),same_order=ordering[a]==ordering[b],same_action=int(action[a])==int(action[b]),readout_cos=float(f[a]@f[b]/max(1e-12,np.linalg.norm(f[a])*np.linalg.norm(f[b]))),state_results=zz))
  diag=dict(rank=int(np.linalg.matrix_rank(f.astype(np.float64))),trunk_rank=int(np.linalg.matrix_rank(tc.astype(np.float64))),active_channels=(f>0).sum(0).tolist(),distinct_total_actions=len(set(action.tolist())),same_mask_distinct_orders={str(k):len(set(ordering[i] for i in ids)) for k,ids in groups.items()},top_actions=dict(collections.Counter(map(int,action))),opposite_same_action=sum(action[a]==action[b] for a,b in opp),opposite_same_order=sum(ordering[a]==ordering[b] for a,b in opp),raster_opposite_same_action=sum(action[a]==action[b] for a,b in raster),raster_opposite_same_order=sum(ordering[a]==ordering[b] for a,b in raster),right_sign_margin_count=sum(sign(o['bearing'])*np.sign(v)>0 for o,v in zip(os,turnmargin) if sign(o['bearing'])!=0),sign_cases=sum(sign(o['bearing'])!=0 for o in os),same_teacher_turn_count=sum(turn(int(x))==turn(o['teacher']) for x,o in zip(action,os)),row_reconstruct_max_error=maxerr,global_projection=field14,examples=per)
  # Single-field counterfactual: raw input range only, not a legal executable
  # trajectory, report as out-of-distribution sensitivity NOT candidate strength.
  # Frozen weights/other features/masks unchanged.
  ab=[]
  with torch.inference_mode():
   for ids in np.array_split(np.arange(len(c)),max(1,math.ceil(len(c)/16))):
    q=g[ids].copy();q[:,14]/=128.;zz,_,_=forward(model,*[torch.from_numpy(x) for x in (s[ids],q,l[ids],c[ids],np.zeros(len(ids),bool))]);ab.extend(zz[:,0].numpy())
  ab=np.array(ab);aa=ab.argmax(1);diag['counterfactual_field14_div128']=dict(scope='single field scale sensitivity only; no training or current-policy intervention; not physically realized observation',changed_argmax=int((aa!=action).sum()),distinct_actions=len(set(aa.tolist())),opposite_same_action=sum(aa[a]==aa[b] for a,b in opp))
  mdata[name]=diag;np.savez_compressed(out/f'{name}-readout.npz',cell_features=f,trunk_cell=tc,logits=z,chosen=action,turn_margin=turnmargin,forward_reverse_margin=movemargin,counterfactual_argmax=aa)
  print(name,'rank',diag['rank'],'actions',diag['top_actions'],'same order',diag['opposite_same_order'],'of',len(opp),'field14',field14,flush=True)
 report.update(models_diagnostic=mdata,candidate_pairs=candidates,conclusion='Exact full-input alias requires same full feature bytes with different relevant actual public state. Same legal mask or same raster alone is not an input alias. Policy rank, ranking and actual Jacobian quantify learned readout failure separately from encoder information. Any field-14 diagnostic intervention is OOD only. No MCTS targets altered/generated, no optimization/strength claim.')
 dump(out/'report.json',report);print('REPORT',sha(out/'report.json'),N,len(ii),len(opp),len(raster),len(exact_conflicting),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
