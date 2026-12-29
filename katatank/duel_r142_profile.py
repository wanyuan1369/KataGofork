"""Exact original R139 bounded-step timing diagnostic, not new training.
No holdout geometry, Baby, optimizer schedule changes or source mutations.
"""
import argparse,hashlib,json,time,statistics
from pathlib import Path
import numpy as np,torch
import katatank.trainer_step as trainer
import katatank.policy_target_schema as policy
from katatank.duel_r139_fit import BASE,CK,FP,ROWS,BS,row_sha,loads,digest,read,identity
from katatank.trajectory import model_fingerprint
from katatank.checkpoint import load_checkpoint,optimizer_digest
BASE=Path(__file__).resolve().parents[2]
CK=BASE/"R107/private/r71-isolated-lineage/711228-init.ckpt"
def H(b):return hashlib.sha256(b).hexdigest()
def put(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def tensor_map(items):
 out={}
 for n,v in items:
    if v is None:out[n]=None;continue
    a=v.detach().cpu().contiguous().numpy();out[n]=dict(dtype=a.dtype.str,shape=list(a.shape),sha=H(a.tobytes()))
 return out
def ms(ns):return ns/1e6
def one(data,td,ids,rowreg,cksha):
 torch.manual_seed(1421229);np.random.seed(1421229)
 start=time.perf_counter_ns()
 parent=load_checkpoint(CK,expected_file_sha256=cksha);t=trainer.TrainerStep(parent.model,BS,swa_period=96,research_no_lr_warmup=True)
 init_ms=ms(time.perf_counter_ns()-start);assert model_fingerprint(t.model)==FP and t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0
 timing={};counts={}
 def wrap(name,fn):
    def measured(*a,**kw):
      st=time.perf_counter_ns()
      try:return fn(*a,**kw)
      finally:timing[name]=timing.get(name,0)+time.perf_counter_ns()-st;counts[name]=counts.get(name,0)+1
    return measured
 original_validate=policy.validate_targets;original_loss=trainer.loss_parts;original_forward=trainer.forward;original_backward=torch.Tensor.backward;original_step=t.optimizer.step
 try:
    policy.validate_targets=wrap('full_validate_targets',original_validate);trainer.loss_parts=wrap('loss_parts_total',original_loss);trainer.forward=wrap('forward',original_forward);torch.Tensor.backward=wrap('backward',original_backward);t.optimizer.step=wrap('optimizer_step',original_step)
    st=time.perf_counter_ns();assert all(row_sha(data,td,int(k))==rowreg[int(k)] for k in ids);row_ms=ms(time.perf_counter_ns()-st)
    st=time.perf_counter_ns();m=t.step(data,td,ids);step_ms=ms(time.perf_counter_ns()-st)
 finally:
    policy.validate_targets=original_validate;trainer.loss_parts=original_loss;trainer.forward=original_forward;torch.Tensor.backward=original_backward;t.optimizer.step=original_step
 assert counts.get('full_validate_targets')==1 and counts.get('loss_parts_total')==counts.get('forward')==counts.get('backward')==counts.get('optimizer_step')==1 and t.state['global_step_samples']==8
 tm={k:ms(v) for k,v in timing.items()};tm.update(row_hash=row_ms,step=step_ms,outer_total=row_ms+step_ms,init=init_ms,loss_nonvalidate_nonforward=tm['loss_parts_total']-tm['full_validate_targets']-tm['forward'],other_step=step_ms-tm['loss_parts_total']-tm['backward']-tm['optimizer_step'])
 return dict(clock_ms=tm,calls=counts,metric=m,model=tensor_map(t.model.state_dict().items()),grad=tensor_map((k,v.grad) for k,v in t.model.named_parameters()),optimizer_digest=optimizer_digest(t.optimizer.state_dict()),swa=tensor_map(t.swa_model.state_dict().items()),state_samples=t.state['global_step_samples'],lookahead_counter=t.env['lookahead_counter'])
def main(out,reps):
 out.mkdir(exist_ok=False);torch.set_num_threads(1);torch.set_num_interop_threads(1);assert not identity()['dirty'];assert reps>=3
 p=BASE/'r139-fit';reg=read(p/'registration.json');rr=read(p/'row-registry.json');order=read(p/'order.json');assert reg['parent_ck_sha']==digest(CK) and digest(p/'row-registry.json')==reg['row_registry_sha'] and digest(p/'order.json')==reg['order_sha'] and reg['parent_fp']==FP
 audit=BASE/'r135-course-independent-audit/report.json';assert digest(audit)==reg['independent_review_sha']
 sets={}
 for g in (0,2):
    ref=reg['source_rows'][g];rep=ref['representative'];f=BASE/'r135-mixed-course'/str(rep)
    assert all(digest(f/n)==h for n,h in ref['reports'][str(rep)].items());data=loads(f);td=np.load(f/'td.npy',allow_pickle=False);assert len(td)==ROWS[g]
    step,ids=next((i,x[1]) for i,x in enumerate(order) if x[0]==g);ids=np.asarray(ids,np.int64)
    sets[g]=(data,td,ids,rr['rows'][g],dict(game=g,representative=rep,rows=len(td),actual_registered_order_step=step,batch=ids.tolist(),source=ref['reports'][str(rep)],row_hashes=[rr['rows'][g][int(k)] for k in ids]))
 results={str(g):[] for g in sets}
 for i in range(reps):
    for g in ((0,2) if i%2==0 else (2,0)):
      data,td,ids,rowreg,meta=sets[g];res=one(data,td,ids,rowreg,reg['parent_ck_sha']);results[str(g)].append(res)
      put(out/f'game-{g}-rep-{i}.json',res)
      print('R142_PROFILE',g,i,{k:round(v,3) for k,v in res['clock_ms'].items()},flush=True)
 facts=[]
 for g,res in results.items():
    first=res[0]
    for q in res[1:]:
      for k in ('metric','model','grad','optimizer_digest','swa','state_samples','lookahead_counter'):assert q[k]==first[k],(g,k)
    phase={k:dict(min=min(v['clock_ms'][k] for v in res),median=statistics.median(v['clock_ms'][k] for v in res),max=max(v['clock_ms'][k] for v in res)) for k in first['clock_ms']}
    frac=[r['clock_ms']['full_validate_targets']/r['clock_ms']['outer_total'] for r in res]
    facts.append(dict(**sets[int(g)][4],phase_ms=phase,validation_share_outer=statistics.median(frac),repetitions=len(res),identical_metric_model_grad_optimizer_swa=True,metric=first['metric'],profile_files={f'game-{g}-rep-{i}.json':digest(out/f'game-{g}-rep-{i}.json') for i in range(reps)}))
 put(out/'report.json',dict(source=identity(),R139_registration_sha=digest(p/'registration.json'),independent_review_sha=digest(audit),row_registry_sha=digest(p/'row-registry.json'),order_sha=digest(p/'order.json'),parent_ck_sha=reg['parent_ck_sha'],parent_fp=FP,repetitions=reps,facts=facts,scope='Original TrainerStep and original full validate_targets unchanged, Python timing wrappers delegate exact functions. Fresh same parent model, empty optimizer and SWA each single step. Long and short real registered sources, first registered batch per source, not actual warm history of later batches. No new training candidate, no held/Baby data. Step times measured under shared host load; per-stage ratios more robust, no deployment implication.'))
 print('R142_DONE',[(x['game'],x['rows'],x['phase_ms']['step']['median'],x['phase_ms']['full_validate_targets']['median'],x['validation_share_outer']) for x in facts],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--reps',type=int,default=3);a=p.parse_args();main(a.out,a.reps)
