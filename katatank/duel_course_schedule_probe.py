"""R66 fixed-batch overfit / original CLI warmup switch isolation.
No game evaluation until fixed-batch gate AND whole-game inner gate pass.
Both original SGD states and all data/sequence/seed are identical. Explicit
local terminal action CE and value CE, not original MCTS or TD targets.
"""
import argparse,json,hashlib,math,subprocess
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from katatank.duel_beam_transfer import dataset,probe,gate,BASE,FINGER
from katatank.duel_beam_course import initial,native,game
from katatank.duel_provenance import identity
from katatank.duel_2p_pool import sha
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.nn_model import forward
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.duel_event_oracle import Oracle
import tempfile
def h(b):return hashlib.sha256(b).hexdigest()
def verify(root,p):
 maps=json.load(open(root/'maps.json'));lookup={r['map_sha256']:r for r in maps};count=0
 with tempfile.TemporaryDirectory() as temp:
  oracle=Oracle(temp)
  for key in sorted({(str(g),int(s)) for g,s in zip(p[7],p[8])}):
   r=lookup[key[0]];folder=root/f"{r['index']}-{key[1]}";fact=json.load(open(folder/'report.json'));t=folder/'teacher.json'
   if sha(t)!=fact['teacher']['tape_sha'] or not fact['positive'] or fact['teacher']['enemy_self_hits'] or fact['teacher']['self_hits']:raise ValueError('unclean teacher')
   rows=np.flatnonzero((p[7]==key[0])&(p[8]==key[1]));ix={int(p[9][i]):i for i in rows};ar=initial(r);events=[]
   for tick,acts in json.load(open(t)):
    if ar.tick!=tick:raise ValueError('tick')
    if tick in ix:
      i=ix[tick];enc=encode_public(*ar.observation(key[1]));target=int(p[5][i])
      if any(not np.array_equal(enc[j],p[j][i]) for j in range(5)) or not enc[2][target] or ACTIONS[target]!=acts[key[1]] or float(p[6][i])!=fact['teacher']['score']:raise ValueError('teacher label')
      count+=1
    events+=oracle.step(ar,acts)
   if not ar.terminal or native(ar)!=fact['teacher']['terminal'] or events!=fact['teacher']['events']:raise ValueError('terminal')
 if count!=122:raise ValueError('row count')
 return count
def audit(t,path):
 raw=torch.load(path,map_location='cpu',weights_only=True);s=raw['train_state'];env=t.env
 if t.optimizer_name!='SGD' or t.swa_model is None or s['global_step_samples']!=t.state['global_step_samples'] or optimizer_digest(raw['optimizer'])!=optimizer_digest(t.optimizer.state_dict()):raise ValueError('optimizer restore')
 if t.lr_scale!=1 or env['lookahead_alpha']!=.5 or env['head_lr_factor']!=.5 or env['no_lr_warmup']:raise ValueError('unexpected prior schedule options')
 old=[dict(group=x['group_name'],lr=x['lr'],weight_decay=x['weight_decay'],momentum=x['momentum']) for x in t.optimizer.param_groups]
 env['update_and_return_lr_and_wd']('never')
 same=[dict(group=x['group_name'],lr=x['lr'],weight_decay=x['weight_decay'],momentum=x['momentum']) for x in t.optimizer.param_groups]
 if old!=same:raise ValueError('restored scheduler differs')
 for x in same:
    head=x['group'] in ('output','output_noreg')
    if abs(x['lr']-(.00003*.05*t.lr_scale*(.5 if head else 1)/.5))>1e-12:raise ValueError('LR equation')
    base=1e-8 if x['group'] in ('input_noreg','noreg','output_noreg') else 1e-6
    if abs(x['weight_decay']-base*t.batch_size/256)>1e-12:raise ValueError('WD equation')
    if x['momentum']!=.9:raise ValueError('momentum')
 return dict(checkpoint_sha=sha(path),samples=t.state['global_step_samples'],lr_scale=t.lr_scale,optimizer_digest=optimizer_digest(t.optimizer.state_dict()),optimizer_restore_matches_raw=True,swa_fingerprint=model_fingerprint(t.swa_model),lookahead_counter=env['lookahead_counter'],group_settings=same,upstream_train_blob=subprocess.check_output(['git','hash-object','python/train.py'],text=True).strip(),trainer_wrapper_blob=subprocess.check_output(['git','hash-object','katatank/trainer_step.py'],text=True).strip(),public_cli='-no-lr-warmup; original update_and_return_lr_and_wd warmup 1/20 under 250000, per-sample SGD=0.00003*scale, alpha=.5, output factor=.5; fixup SGD weight decay 1e-6 or 1e-8 times batch/256',parameter_scope='all trainable layers, unchanged original SGD/momentum/Lookahead/SWA')
def fixedprobe(m,p,neg,pos,ni):
 m.eval()
 with torch.inference_mode():
    batch=[torch.from_numpy(np.concatenate((p[k][pos],neg[k][ni]))) for k in range(5)]
    logits,value,_=forward(m,*batch);q=logits[:6,0].numpy();v=torch.softmax(value,1)[:,0].tolist()
    y=p[5][pos];target=q[np.arange(6),y];other=q.copy();other[np.arange(6),y]=-np.inf;margin=target-other.max(1);pred=q.argmax(1);fire=np.asarray([ACTIONS[int(k)].get('fire',False) for k in y]);probs=torch.softmax(torch.from_numpy(q),1).numpy()[np.arange(6),y]
 return dict(targets=y.tolist(),predicted=pred.tolist(),correct=int((pred==y).sum()),fire_correct=int((pred[fire]==y[fire]).sum()),fire_count=int(fire.sum()),margins=margin.tolist(),probabilities=probs.tolist(),values_positive=v[:6],values_negative=v[6:],ce=float(-np.log(np.maximum(probs,1e-30)).mean()))
def fixedgate(z):return z['correct']>=5 and z['fire_correct']==2 and min(z['values_positive'])>max(z['values_negative'])
def update(t,p,n,pos,neg,step,phase,log):
 from katago.train.trainloop_helpers import clip_gradients_and_record
 batch=[torch.from_numpy(np.concatenate((p[k][pos],n[k][neg]))) for k in range(5)];y=torch.tensor(p[5][pos],dtype=torch.long)
 pts=torch.cat((torch.as_tensor(p[6][pos],dtype=torch.float32)/100,torch.zeros(2)));target=torch.stack((pts,1-pts,torch.zeros_like(pts)),1)
 t.model.train();t.optimizer.zero_grad(set_to_none=True);logits,value,_=forward(t.model,*batch);lp=F.cross_entropy(logits[:6,0],y,reduction='sum');lv=-(F.log_softmax(value,1)*target).sum();loss=.93*lp+.6*lv
 if not torch.isfinite(loss):raise ValueError('loss')
 loss.backward()
 named=list(t.model.named_parameters());before={k:v.detach().clone() for k,v in named}
 grads={k:float(v.grad.detach().norm()) if v.grad is not None else None for k,v in named}
 if any(x is not None and not math.isfinite(x) for x in grads.values()):raise ValueError('gradient')
 cap=2500.*math.sqrt(t.batch_size/256.)/math.sqrt(max(1e-7,t.lr_scale));clip_gradients_and_record(t.model,cap,{},t.batch_size)
 clipped={k:float(v.grad.detach().norm()) if v.grad is not None else None for k,v in named}
 settings=[dict(group=g['group_name'],lr=g['lr'],wd=g['weight_decay']) for g in t.optimizer.param_groups]
 t.optimizer.step();delta={k:float((v.detach()-before[k]).norm()) for k,v in named};t.state['global_step_samples']+=t.batch_size;t.env['batch_count_this_epoch']=t.state['global_step_samples']//t.batch_size;exec(t.env['schedule_update'],t.env);exec(t.lookahead,t.env)
 if t.swa_model is not None:exec(t.swa_update,t.env)
 committed={k:float((v.detach()-before[k]).norm()) for k,v in named}
 if not any(v>0 for v in delta.values()):raise ValueError('no update')
 print(json.dumps(dict(step=step,phase=phase,positive=pos.tolist(),negative=neg.tolist(),loss=float(loss.detach()),policy=float(lp.detach()),value=float(lv.detach()),group_settings=settings,gradient_l2=grads,clipped_l2=clipped,actual_sgd_delta_l2=delta,actual_after_lookahead_delta_l2=committed,samples=t.state['global_step_samples'])),file=log,flush=True)
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);code=identity();root=Path(a.course);fit=Path(a.fit);out=Path(a.out);out.mkdir(exist_ok=False)
 if code['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or code['fire_profile']!='locked-flight-2p-v3' or sha(a.checkpoint)!=BASE:raise ValueError('base')
 p,part,n,nfacts=dataset(root,fit);count=verify(root,p)
 t0=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
 if model_fingerprint(t0.model)!=FINGER:raise ValueError('fingerprint')
 au=audit(t0,a.checkpoint);(out/'schedule-audit.json').write_text(json.dumps(au,indent=2))
 itr=np.flatnonzero(~part);fire=np.asarray([ACTIONS[int(k)].get('fire',False) for k in p[5]]);ft=itr[fire[itr]];mt=itr[~fire[itr]];nt=np.flatnonzero(~n[5]);chosen=[]
 for i in mt:
    if int(p[5][i]) not in {int(p[5][q]) for q in chosen}:chosen.append(int(i))
    if len(chosen)==4:break
 pos=np.asarray(list(ft[:2])+chosen);neg=np.asarray([int(next(k for k in nt if str(n[6][k])==g)) for g in sorted(set(n[6][nt].tolist()))])
 if len(pos)!=6 or len(neg)!=2:raise ValueError('fixed batch')
 sealed=Path(a.sealed_holdout)
 plan=dict(source=code,schedule_audit_sha=sha(out/'schedule-audit.json'),base_sha=BASE,feature=FEATURE_SCHEMA,course_sha=sha(root/'course.npz'),verified_teacher_rows=count,train_positive=len(itr),inner_positive=int(part.sum()),train_negative=len(nt),inner_negative=int(n[5].sum()),fixed_positive=pos.tolist(),fixed_negative=neg.tolist(),fixed_true_actions=p[5][pos].tolist(),fixed_fires=[int(x) for x in p[5][pos] if ACTIONS[int(x)].get('fire')],fixed_phase_steps=96,full_phase_max_steps=96,max_total_steps=384,arms=['warmup','no-lr-warmup'],single_factor='official upstream -no-lr-warmup flag; same source optimizer state, fixed samples, original effective lr_scale unchanged',loss='explicit course action CE .93 and true terminal value CE .6, six positive and two negative value-only; no search counts or TD',fixed_gate='5/6 correct and both fire correct; min 6 positive values exceeds max two negative values',inner_gate='same prior 50% target argmax, >=2/3 fire correct, positive mean value>negative mean value on whole maps never optimized',sealed_holdout_sha=sha(sealed),sealed_holdout_opened=False)
 (out/'registration.json').write_text(json.dumps(plan,indent=2));before=fixedprobe(t0.model,p,n,pos,neg);(out/'before.json').write_text(json.dumps(before,indent=2))
 arms={}
 for arm in ('warmup','no-lr-warmup'):
    d=out/arm;d.mkdir();t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
    t.env['no_lr_warmup']=arm=='no-lr-warmup';t.env['update_and_return_lr_and_wd']('never')
    if any(abs(g['lr']-(.00003*(1 if arm=='no-lr-warmup' else .05)*(.5 if g['group_name'] in ('output','output_noreg') else 1)/.5))>1e-12 for g in t.optimizer.param_groups):raise ValueError('single switch schedule')
    metrics=[];log=open(d/'steps.jsonl','x',buffering=1)
    for step in range(1,97):
       update(t,p,n,pos,neg,step,'fixed',log)
       if step%12==0:
          z=fixedprobe(t.model,p,n,pos,neg);metrics.append(dict(step=step,phase='fixed',probe=z));(d/'probes.json').write_text(json.dumps(metrics,indent=2));print(arm,step,'fixed',z['correct'],z['fire_correct'],flush=True)
    fixed=metrics[-1]['probe'];passed=fixedgate(fixed);inner=probe(t.model,p,part,n);full=0
    if passed:
      rng=np.random.default_rng(661228)
      for step in range(97,193):
        pp=np.concatenate((rng.choice(ft,2,replace=True),rng.choice(mt,4,replace=True)));nn=rng.choice(nt,2,replace=True)
        update(t,p,n,pp,nn,step,'full',log);full+=1
        if step%24==0:
           inner=probe(t.model,p,part,n);metrics.append(dict(step=step,phase='full',probe=inner));(d/'probes.json').write_text(json.dumps(metrics,indent=2));print(arm,step,'inner',inner['inner']['target_correct'],inner['inner']['fire_correct'],flush=True)
    log.close();fp=model_fingerprint(t.model);path=d/'candidate.ckpt';save_checkpoint(t,path,'b2c16')
    if model_fingerprint(load_checkpoint(path).model)!=fp:raise ValueError('checkpoint')
    arms[arm]=dict(steps=96+full,fixed_pass=passed,fixed=fixed,inner=inner,inner_pass=passed and gate(inner),checkpoint_sha=sha(path),fingerprint=fp,requires_reapply_original_cli_no_lr_warmup=(arm=='no-lr-warmup'))
    (d/'report.json').write_text(json.dumps(arms[arm],indent=2))
 elig=[k for k,v in arms.items() if v['inner_pass']];selected=max(elig,key=lambda k:(arms[k]['inner']['inner']['target_correct'],arms[k]['inner']['inner']['fire_correct'],k=='warmup')) if elig else None
 rep=dict(source=code,registration_sha=sha(out/'registration.json'),schedule_audit_sha=sha(out/'schedule-audit.json'),before=before,arms=arms,total_steps=sum(v['steps'] for v in arms.values()),selected=selected,new_holdout_opened=False)
 (out/'report.json').write_text(json.dumps(rep,indent=2));print('gate',[(k,v['fixed_pass'],v['inner_pass']) for k,v in arms.items()],selected,flush=True)
 if selected:
    if sha(sealed)!=plan['sealed_holdout_sha']:raise ValueError('holdout changed')
    hold=json.load(open(sealed));scores=[]
    with tempfile.TemporaryDirectory() as tmp:
     oracle=Oracle(tmp)
     for mode,path in [('baseline',Path(a.checkpoint)),('candidate',out/selected/'candidate.ckpt')]:
      model=load_checkpoint(path).model.eval()
      for r in hold:
       for seat in (0,1):
        tape,trees,rows,f=game(oracle,r,seat,model,False);q=out/f"fresh-{mode}-{r['index']}-{seat}.json";q.write_text(json.dumps(tape,separators=(',',':')));f.update(mode=mode,map=r['map_sha256'],seat=seat,tape_sha=sha(q));scores.append(f);print(mode,r['index'],seat,f['score'],f['shots'],f['hits'],flush=True)
    (out/'fresh-report.json').write_text(json.dumps(dict(selected=selected,facts=scores),indent=2));rep['new_holdout_opened']=True;(out/'report.json').write_text(json.dumps(rep,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('checkpoint','course','fit','sealed-holdout','out'):p.add_argument('--'+k,required=True)
 main(p.parse_args())
