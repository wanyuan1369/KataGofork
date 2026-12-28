"""Train-only policy head reset cause probe: freeze original trunk/value.
Same data, original head SGD and Lookahead, both clear head momentum. Only
experimental difference is exact upstream fresh adapted policy head state.
No true deployment checkpoint or official validation. No MCTS labels.
"""
import argparse,json,hashlib,math,collections
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from katatank.nn_model import build_model,forward
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.nn_features import FEATURE_SCHEMA,ACTIONS
from katatank.duel_provenance import identity
from katatank.duel_2p_pool import sha
from katatank.duel_course_schedule_probe import BASE,FINGER
from katatank.duel_beam_transfer import dataset
def h(b):return hashlib.sha256(b).hexdigest()
def tensorhash(t):
 a=t.detach().cpu().contiguous().numpy();return h(a.tobytes())
def evaluate(m,p,rows):
 m.eval();pred=[];margin=[];probs=[];features=[];targets=p[5][rows]
 def hook(mod,args):features.append(args[0].detach().clone())
 handle=m.policy_head.conv2p.register_forward_pre_hook(hook)
 with torch.no_grad():
  for i in range(0,len(rows),16):
    j=rows[i:i+16];q,v,_=forward(m,*[torch.from_numpy(x[j]) for x in p[:5]]);log=q[:,0];target=torch.from_numpy(p[5][j]).long();sel=log[torch.arange(len(j)),target];other=log.clone();other[torch.arange(len(j)),target]=-torch.inf
    margin.extend((sel-other.max(1).values).tolist());pred.extend(log.argmax(1).tolist());probs.extend(torch.softmax(log,1)[torch.arange(len(j)),target].tolist())
 handle.remove();cell=torch.from_numpy(p[3][rows]).long();feat=torch.cat(features).flatten(2).gather(2,cell[:,None,None].expand(-1,features[0].shape[1],1)).squeeze(2).numpy()
 fire=np.asarray([ACTIONS[int(i)].get('fire',False) for i in targets]);match=np.asarray(pred)==targets
 return dict(n=len(rows),targets=targets.tolist(),predicted=pred,correct=int(match.sum()),fire_n=int(fire.sum()),fire_correct=int(match[fire].sum()),ce=float(-np.log(np.maximum(probs,1e-30)).mean()),margin=margin,median_margin=float(np.median(margin)),active_channels=(feat>0).sum(0).tolist(),channel_std=feat.std(0).tolist(),matrix_rank=int(np.linalg.matrix_rank(feat)),actual_fire_argmax=int(sum(ACTIONS[int(j)].get('fire',False) for j in pred)))
def update(t,p,rows,log):
 from katago.train.trainloop_helpers import clip_gradients_and_record
 t.model.train();t.optimizer.zero_grad(set_to_none=True);x=[torch.from_numpy(v[rows]) for v in p[:5]]
 q,_,_=forward(t.model,*x);target=torch.from_numpy(p[5][rows]).long();loss=.93*F.cross_entropy(q[:,0],target,reduction='sum')
 loss.backward();head=[(k,v) for k,v in t.model.named_parameters() if k.startswith('policy_head.')]
 before={k:v.detach().clone() for k,v in head};grads={k:float(v.grad.norm()) if v.grad is not None else None for k,v in head}
 if any(g.grad is not None for k,g in t.model.named_parameters() if not k.startswith('policy_head.')):raise ValueError('frozen trunk gradient')
 cap=2500.*math.sqrt(t.batch_size/256.)/math.sqrt(max(1e-7,t.lr_scale));clip_gradients_and_record(t.model,cap,{},t.batch_size);t.optimizer.step();delta={k:float((v.detach()-before[k]).norm()) for k,v in head}
 t.state['global_step_samples']+=t.batch_size;t.env['batch_count_this_epoch']=t.state['global_step_samples']//t.batch_size;exec(t.env['schedule_update'],t.env);exec(t.lookahead,t.env)
 # SWA is intentionally not advanced in this head-only diagnostic; original
 # averaged model state remains unchanged, output only isolated weights.
 print(json.dumps(dict(row_indices=rows.tolist(),loss=float(loss.detach()),gradient_l2=grads,sgd_delta_l2=delta,lookahead_delta_l2={k:float((v.detach()-before[k]).norm()) for k,v in head},samples=t.state['global_step_samples'])),file=log,flush=True)
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);src=identity();out=Path(a.out);out.mkdir(exist_ok=False)
 if src['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or sha(a.checkpoint)!=BASE:raise ValueError('source')
 p,part,n,nfacts=dataset(Path(a.course),Path(a.fit));train=np.flatnonzero(~part);inner=np.flatnonzero(part)
 original=json.load(open(a.fixed_registration));fixed=np.asarray(original['fixed_positive'])
 if len(fixed)!=6 or not set(fixed)<=set(train):raise ValueError('fixed rows')
 # Keep fixed six diagnostic target distribution across both arms by
 # duplicating first two fixed rows once each to retain original eight batch.
 fixed8=np.concatenate((fixed,fixed[:2]))
 plan=dict(source=src,base_sha=BASE,base_fingerprint=FINGER,train_rows=train.tolist(),inner_rows=inner.tolist(),fixed_rows=fixed8.tolist(),course_data_sha=sha(Path(a.course)/'course.npz'),fixed_registration_sha=sha(a.fixed_registration),reset_seed=617,scope='head-only fixed trunk/value, policy CE with actual teacher action, original SGD and Lookahead, original documented no-warmup flag (both); policy head momentum only cleared both; fresh arm copies exact original build_model initialized policy_head incl biases, lookahead policy head cache reset both; SWA historical state unchanged, NO deployable resume checkpoint; state_dict only',steps_fixed=96,steps_full_if_fixed_gate=96,batch_size=8,fixed_gate='>=5 of six original fixed rows argmax and both fire rows; if passes train on full 61 with deterministic sampling; same inner 61 actual legal action evaluation, no holdout.')
 (out/'registration.json').write_text(json.dumps(plan,indent=2))
 arms={}
 for arm in ('preserve','reset'):
    d=out/arm;d.mkdir();t=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD')
    if model_fingerprint(t.model)!=FINGER:raise ValueError('base fingerprint')
    before={k:tensorhash(v) for k,v in t.model.state_dict().items() if not k.startswith('policy_head.')}
    if arm=='reset':
       torch.manual_seed(617);fresh=build_model('b2c16');t.model.policy_head.load_state_dict(fresh.policy_head.state_dict(),strict=True)
    cleared=[]
    for k,v in t.model.named_parameters():
       if k.startswith('policy_head.'):
          if v in t.optimizer.state:del t.optimizer.state[v];cleared.append(k)
          t.env['lookahead_cache'][v]=v.detach().clone()
       else:v.requires_grad_(False)
    t.env['no_lr_warmup']=True;t.env['update_and_return_lr_and_wd']('never')
    baseline=dict(fixed=evaluate(t.model,p,fixed),train=evaluate(t.model,p,train),inner=evaluate(t.model,p,inner))
    (d/'before.json').write_text(json.dumps(baseline,indent=2));log=open(d/'steps.jsonl','x',buffering=1);probes=[]
    for step in range(1,97):
       update(t,p,fixed8,log)
       if step%12==0:
          z=evaluate(t.model,p,fixed);probes.append(dict(step=step,fixed=z));(d/'probes.json').write_text(json.dumps(probes,indent=2))
          print(arm,step,z['correct'],z['fire_correct'],flush=True)
    fixedend=probes[-1]['fixed'];passed=fixedend['correct']>=5 and fixedend['fire_correct']==2;full=0
    if passed:
       rng=np.random.default_rng(66122817)
       for step in range(97,193):
          rows=rng.choice(train,t.batch_size,replace=True);update(t,p,rows,log);full+=1
          if step%24==0:print(arm,step,'full',evaluate(t.model,p,inner)['correct'],flush=True)
    log.close()
    after={k:tensorhash(v) for k,v in t.model.state_dict().items() if not k.startswith('policy_head.')}
    if before!=after:raise ValueError('frozen tensor changed')
    end=dict(fixed=evaluate(t.model,p,fixed),train=evaluate(t.model,p,train),inner=evaluate(t.model,p,inner))
    pth=d/'diagnostic-weights.pt';torch.save(t.model.state_dict(),pth)
    rec=dict(before=baseline,after=end,fixed_gate_pass=passed,steps=96+full,cleared_policy_optimizer_state=cleared,frozen_tensors_exact=True,weight_sha=sha(pth),model_fingerprint=model_fingerprint(t.model),scope='diagnostic weights only, non-policy source unchanged; no resume, no external evaluation')
    arms[arm]=rec;(d/'report.json').write_text(json.dumps(rec,indent=2))
 (out/'report.json').write_text(json.dumps(dict(source=src,registration_sha=sha(out/'registration.json'),arms=arms),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('checkpoint','course','fit','fixed-registration','out'):p.add_argument('--'+k,required=True)
 main(p.parse_args())
