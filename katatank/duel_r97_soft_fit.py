"""R97 same immutable R92 source/dose, original processed player-soft only."""
import argparse,collections,copy,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from katatank.duel_r92_mix_admission import check,SCHEMA as OLD_SCHEMA,SOURCE as OLD_SOURCE
from katatank.course97_row_commitment import SCHEMA,SOURCE,RECIPE
from katatank.course92_row_commitment import REGISTRY_SHA as OLD_REGISTRY_SHA
from katatank.processed_player_soft import target as soft_target,verify as soft_verify
from katatank.checkpoint import optimizer_digest
from katatank.course97_row_commitment import REGISTRY_SHA,FIELDS,validate_bound_rows,validate_schedule
from katatank.policy_target_schema import LCB_PROFILE
from katatank.duel_r71_isolated_lineage import read,dump,require,setup,snapshot
from katatank.duel_provenance import identity
from katatank.nn_model import build_model,forward
from katatank.nn_features import FEATURE_SCHEMA,ACTIONS
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.duel_r70_fire_coverage import sha,FIRE
BS=8;SEED=711228;STEPS=2040
def corpus(w):
 p,entries,chunks=check(w);out=[]
 for e,(x,td,points) in zip(entries,chunks):
  x.update(td=td,terminal_points=points,schema=SCHEMA,source=SOURCE,hero_seat=e['seat'],conditional_mode='guide',corpus_receipt_sha=e['receipt'],course_label_sha=e['labels_sha'],course_map_sha=e['map'],course_batch_receipt_sha=e['batch_receipt'],course_archive=e['archive'],course_root_sha=e['root_sha'],course_root_tick=e['root_tick'],target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic',course_row_ids=np.arange(e['rows'],dtype=np.int64));validate_bound_rows(x,td);out.append(x)
 return dict(entries=entries,order=p['schedule']),out
def batch(x,ids):
 return {k:(v[ids] if k in FIELDS or k=='course_row_ids' else v) for k,v in x.items() if k!='td'}
def clone(x):return copy.deepcopy(x)
def metrics(m,chunks):
 m.eval();counts=collections.Counter();tot=np.zeros(4);marg=[];fm=[];actions=collections.Counter();readout=[];hooked=[]
 h=m.policy_head.conv2p.register_forward_pre_hook(lambda _,a:hooked.append(a[0].detach().numpy()))
 with torch.no_grad():
  for x in chunks:
   ids=np.arange(len(x['seat']));b=batch(x,ids);tot+=np.array([float(z) for z in loss_parts(m,b,x['td'],ids,processed_player_soft=True)])
   hooked.clear();z,_,_=forward(m,*[torch.from_numpy(x[k]) for k in ('spatial','global_input','legal','cell','prep')]);lo=z[:,0].numpy();a=lo.argmax(1);tar=x['target_normalized'];top=tar.argmax(1);isf=FIRE[top];fmass=tar[:,FIRE].sum(1)>0
   r=hooked[0].reshape(len(ids),m.c_p1,-1);readout.extend(r[np.arange(len(ids)),:,x['cell']]);counts.update(rows=len(ids),processed_top_set_match=int((tar[ids,a]==tar.max(1)).sum()),behavior_chosen_match=int((a==x['chosen']).sum()),fire_top_rows=int(isf.sum()),fire_top_match=int((FIRE[a]&isf&(tar[ids,a]==tar.max(1))).sum()),fire_mass_rows=int(fmass.sum()),fire_chosen_when_mass=int((FIRE[a]&fmass).sum()));actions.update(map(int,a))
   for i,k in enumerate(top):
    alt=lo[i].copy();alt[k]=-np.inf;v=float(lo[i,k]-alt.max());marg.append(v)
    if isf[i]:fm.append(v)
 h.remove();f=np.array(readout);return dict(**counts,action_counts=dict(actions),mean_policy_loss=float(tot[0]/857),mean_value_loss=float(tot[1]/857),mean_TD_loss=float(tot[2]/857),mean_player_soft_loss=float(tot[3]/8/857),mean_player_soft_weighted=float(tot[3]/857),mean_top_margin=float(np.mean(marg)),mean_fire_top_margin=float(np.mean(fm)),readout_rank=int(np.linalg.matrix_rank(f.astype(np.float64))),positive_channels=(f>0).sum(0).tolist())
def exact_soft_proof(model,chunks,q,td,rows):
    # Execute exact original player target statements (no opponent channel).
    soft_verify()
    text=(Path(__file__).resolve().parents[1]/'python/katago/train/metrics_pytorch.py').read_text().splitlines()
    exact=[line.strip() for line in text if line.strip() in (
        'target_policy_player = target_policy_ncmove[:, 0, :]',
        'target_policy_player = target_policy_player / torch.sum(target_policy_player, dim=1, keepdim=True)',
        'target_policy_player_soft = (target_policy_player + 1e-7) * policymask',
        'target_policy_player_soft = torch.pow(target_policy_player_soft, 0.25)',
        'target_policy_player_soft /= torch.sum(target_policy_player_soft, dim=1, keepdim=True)')]
    require(len(exact)==5,'original source boundary')
    code='\n'.join(exact)
    def original(int16,legal):
        env=dict(torch=torch,target_policy_ncmove=int16.float().unsqueeze(1),policymask=legal)
        exec(compile(code,'pinned_original_player_soft','exec'),env);return env['target_policy_player_soft']
    changed=0;epsilon_rows=0;max_l1=0.;allrows=0
    for x in chunks:
        z=torch.from_numpy(x['target_int16']);l=torch.from_numpy(x['legal']);v=torch.from_numpy(x['search_visits'].astype(np.int16));a=soft_target(z,l);ref=original(z,l);require(torch.equal(a,ref),'exact original expression')
        b=soft_target(v,l);delta=(a-b).abs().sum(1);changed+=int((delta>1e-7).sum());max_l1=max(max_l1,float(delta.max()))
        epsilon_rows+=int(((z==0)&l&(a>0)).any(1).sum());allrows+=len(z)
        require(torch.allclose(a.sum(1),torch.ones(len(a)),atol=2e-7) and bool((a[~l]==0).all()),'legal normalized soft')
    require(allrows==857 and changed>0 and epsilon_rows>0,'real processed vs raw distinction')
    model.eval()
    oldq=dict(q,schema=OLD_SCHEMA,source=OLD_SOURCE)
    p0=loss_parts(model,oldq,td,rows);p1=loss_parts(model,q,td,rows,processed_player_soft=True)
    require(len(p0)==3 and len(p1)==4 and all(torch.equal(a,b) for a,b in zip(p0,p1[:3])),'old PVT exact preserved')
    policy,value,raw=forward(model,*[torch.from_numpy(q[k]) for k in ('spatial','global_input','legal','cell','prep')])
    from katago.train.metrics_pytorch import Metrics
    metrics=Metrics(1,model);metrics.policy_len=len(ACTIONS);legal=torch.from_numpy(q['legal']);quant=torch.from_numpy(q['target_int16']);weight=torch.ones(len(rows))
    direct=metrics.loss_policy_player_samplewise(policy[:,2].masked_fill(~legal,-5000.),original(quant,legal),weight,weight).sum()
    require(torch.equal(p1[3],8*direct),'exact original weighted player soft tensor')
    g=torch.autograd.grad(p1[3],model.policy_head.conv2p.weight)[0];A=len(ACTIONS)
    require(bool((g[:2*A]==0).all()) and bool((g[3*A:]==0).all()) and float(g[2*A:3*A].norm())>0,'player head2 only gradient')
    return dict(source=identity(),recipe=RECIPE,source_expression=exact,allrows=allrows,processed_vs_raw_soft_changed_rows=changed,legal_unvisited_epsilon_rows=epsilon_rows,max_L1_difference=max_l1,original_PVT_exact=True,weighted_player_soft_exact=True,first_parts=[float(z.detach()) for z in p1],head2_gradient_norm=float(g[2*A:3*A].norm()),other_head_gradient_norm=float(torch.cat((g[:2*A],g[3*A:]),dim=0).norm()),no_opponent_label=True)
def main(w,out):
 require(not identity()['dirty'] and FEATURE_SCHEMA=='katatank-public-subcell-v2','clean world source');out.mkdir(exist_ok=False);plan,xs=corpus(w);order=plan['order'];dump(out/'corpus.json',dict(schema=FEATURE_SCHEMA,loss_recipe=RECIPE,old_registry_sha=OLD_REGISTRY_SHA,complete_corpus=True,train_map_hashes=sorted({e['map'] for e in plan['entries']}),entries=plan['entries'],order=order,registry_sha=REGISTRY_SHA,baby_role='not_present'))
 require(sha(w/'r92-mix-fit/corpus.json')=='1111c7e415c39616ba781d34b8630c6daab84bfe323e3e86638a552d663f293f','old frozen R92 corpus SHA');old_corpus=read(w/'r92-mix-fit/corpus.json');require(old_corpus['entries']==plan['entries'] and old_corpus['order']==order,'exact R92 schedule and source records')
 for i,(j,ids) in enumerate(order):
  q=batch(xs[j],ids);validate_schedule(q,np.arange(BS),i*8,BS);validate_bound_rows(q,xs[j]['td'][ids])
 torch.manual_seed(SEED);t=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD',registered_course=SCHEMA,processed_player_soft=True)
 old=torch.load(w/'r80-capacity/b4c32/initial.ckpt',weights_only=True,map_location='cpu');require(all(torch.equal(v,old['model'][k]) for k,v in t.model.state_dict().items()),'exact initial tensors')
 init=out/'initial.ckpt';save_checkpoint(t,init,'b4c32');before=snapshot(t);params={k:p.detach().clone() for k,p in t.model.named_parameters()};blocks=[dict(step=0,state=before,metrics=metrics(t.model,xs))]
 j,ids=order[0];x=xs[j];q=batch(x,ids);td=x['td'][ids];r=np.arange(BS);negative={}
 proof=exact_soft_proof(t.model,xs,q,td,r);dump(out/'soft-math-proof.json',proof)
 def reject(name,fn):
  prior=snapshot(t)
  try:fn()
  except ValueError as e:negative[name]=str(e);require(snapshot(t)==prior,'rejection mutated state')
  else:raise RuntimeError('accepted '+name)
 oldq=dict(q,schema=OLD_SCHEMA,source=OLD_SOURCE)
 reject('old-R92-soft-true-loss',lambda:loss_parts(t.model,oldq,td,r,processed_player_soft=True))
 reject('new-R97-soft-false-loss',lambda:loss_parts(t.model,q,td,r))
 from katatank.registered_course import profile
 reject('old-R92-soft-true-profile',lambda:profile(OLD_SCHEMA,t.model,BS,1.,96,'SGD',False,False,False,True,False))
 reject('new-R97-soft-false-profile',lambda:profile(SCHEMA,t.model,BS,1.,96,'SGD',False,False,False,False,False))
 reject('R97-old-source-batch',lambda:t.step(oldq,td,r))
 for k in ('target_int16','search_visits','spatial','global_input','cell','search_q_wl','course_row_ids'):
  b=clone(q);b[k].flat[0]+=1 if b[k].dtype.kind in 'iu' else np.float32(.125);reject(k,lambda:loss_parts(t.model,b,td,r,processed_player_soft=True))
 b=td.copy();b[0,0,:]=[.5,.5,0.];require(not np.array_equal(b,td),'td mismatch');reject('td',lambda:loss_parts(t.model,q,b,r,processed_player_soft=True))
 for k in ('course_archive','course_root_sha','course_batch_receipt_sha','corpus_receipt_sha','course_label_sha'):
  b=clone(q);b[k]='a'*64;reject('wrong-'+k,lambda:loss_parts(t.model,b,td,r,processed_player_soft=True))
 b=clone(q);b.pop('course_row_ids');reject('missing-row',lambda:loss_parts(t.model,b,td,r,processed_player_soft=True))
 changed=list(ids);changed[0]=(changed[0]+1)%len(x['seat']);b=batch(x,changed);b['course_row_ids'][0]=q['course_row_ids'][0];reject('genuine-shifted',lambda:loss_parts(t.model,b,x['td'][changed],r,processed_player_soft=True))
 b=batch(x,changed);reject('schedule',lambda:t.step(b,x['td'][changed],r));reject('timing',lambda:t.step(q,td,r,timing_batch={'injected':True}))
 b=clone(q);b['schema']='katatank-integrated-selfplay-v1';b['source']='simultaneous_marginal_search';reject('relabel',lambda:loss_parts(t.model,b,td,r,processed_player_soft=True))
 for k in list(b):
  if k.startswith('course_'):b.pop(k)
 reject('stripped-source',lambda:t.step(b,td,r));t.state['global_step_samples']=8;reject('fake-step',lambda:t.step(q,td,r));t.state['global_step_samples']=0
 # Explicit R91 mechanics tamper tests, restore before actual execution.
 g=t.optimizer.param_groups[0];v=g['momentum'];g['momentum']=0.;reject('wrong-momentum',lambda:t.step(q,td,r));g['momentum']=v
 v=g['weight_decay'];g['weight_decay']=v+1.;reject('wrong-decay',lambda:t.step(q,td,r));g['weight_decay']=v
 par=next(t.model.parameters());saved=par.detach().clone();
 with torch.no_grad():par.add_(1.)
 reject('altered-live-model',lambda:t.step(q,td,r))
 with torch.no_grad():par.copy_(saved)
 cache=t.env['lookahead_cache'][par];sv=cache.clone();cache.add_(1.);reject('altered-lookahead-cache',lambda:t.step(q,td,r));cache.copy_(sv)
 logs=[]
 for step,(j,ids) in enumerate(order,1):
  x=xs[j];b=batch(x,ids);met=t.step(b,x['td'][ids],r);gn={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};require(all(map(math.isfinite,gn.values())) and any(g>0 for g in gn.values()),'real gradients')
  require(math.isclose(met['loss_sum'],.930*met['policy_loss_sum']+.6*met['value_loss_sum']+.6*met['td_loss_sum']+met['player_soft_weighted_loss_sum'],rel_tol=2e-7,abs_tol=3e-5),'four exact loss accounting')
  log=dict(step=step,game=j,rows=ids,metrics=met,gradients=gn,fire_visit_rows=int((x['search_visits'][ids][:,FIRE].sum(1)>0).sum()),lr=[g['lr'] for g in t.optimizer.param_groups],swa_count=int(t.swa_model.n_averaged),live_digest=t._registered_live_digest)
  logs.append(log)
  with (out/'steps.jsonl').open('a') as fl:fl.write(json.dumps(log,separators=(',',':'),allow_nan=False)+'\n')
  if step==6:
   p=out/'six-step.ckpt';save_checkpoint(t,p,'b4c32');again=load_checkpoint(p,expected_config='b4c32',expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=False,expected_processed_player_soft=True,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=sha(p));require(snapshot(again)==snapshot(t),'exact resume')
   ck=torch.load(p,weights_only=True,map_location='cpu');ck['train_state'].pop('tank_registered_binding');ck['train_state'].pop('tank_course80_registry_sha');f=out/'erased-lock-negative.ckpt';torch.save(ck,f)
   def lr(path,**kw):
    kw.setdefault('expected_processed_player_soft',True);return load_checkpoint(path,expected_config='b4c32',expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=False,**kw)
   reject('deleted-lock',lambda:lr(f,expected_processed_player_soft=True,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=sha(f)));reject('wrong-file-sha',lambda:lr(p,expected_processed_player_soft=True,expected_registered_registry=REGISTRY_SHA,expected_file_sha256='a'*64));reject('missing-external-sha',lambda:lr(p,expected_registered_registry=REGISTRY_SHA));reject('missing-registry',lambda:lr(p,expected_file_sha256=sha(p)))
   reject('R97-checkpoint-missing-soft',lambda:load_checkpoint(p,expected_config='b4c32',expected_registered_registry=REGISTRY_SHA,expected_file_sha256=sha(p)))
   reject('R97-checkpoint-soft-false',lambda:load_checkpoint(p,expected_config='b4c32',expected_processed_player_soft=False,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=sha(p)))
   reject('R97-checkpoint-old-registry',lambda:load_checkpoint(p,expected_config='b4c32',expected_processed_player_soft=True,expected_registered_registry=OLD_REGISTRY_SHA,expected_file_sha256=sha(p)))
   dump(out/'first-six.json',dict(source=identity(),checkpoint_sha=sha(p),negatives=negative,steps=logs,registered_registry=REGISTRY_SHA,initial=before,resumed=snapshot(again),exposures_verified=16320));print('R97_GATE',len(negative),flush=True)
  if step in (510,1020,1530,2040):
   blocks.append(dict(step=step,state=snapshot(t),metrics=metrics(t.model,xs),parameter_delta={k:float((p.detach()-params[k]).norm()) for k,p in t.model.named_parameters()}));dump(out/'blocks.json',blocks);print('R97_BLOCK',step,blocks[-1]['metrics'],flush=True)
 require(t.state['global_step_samples']==16320 and len(logs)==2040,'fixed full dose');p=out/'candidate.ckpt';t.state['tank_train_maps']=sorted({e['map'] for e in plan['entries']});t.state['tank_fire_profile']='locked-flight-2p-v3';save_checkpoint(t,p,'b4c32');again=load_checkpoint(p,expected_config='b4c32',expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=False,expected_processed_player_soft=True,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=sha(p));require(snapshot(again)==snapshot(t),'full exact resume')
 dump(out/'fit.json',dict(source=identity(),schema=SCHEMA,registry_sha=REGISTRY_SHA,loss_recipe=RECIPE,math_proof_sha=sha(out/'soft-math-proof.json'),baby_role='not_present',model_source='original KataGo V15 b4c32 seed711228 exact tensor match to R80',original_referee=identity()['referee_c'],before=before,after=snapshot(t),initial_sha=sha(init),candidate_sha=sha(p),steps=logs,blocks=blocks,actual_samples=16320,actual_fire_visit_samples=sum(z['fire_visit_rows'] for z in logs),unique_rows=857,full_resume=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();main(a.workspace,a.out)
