"""Run actual archived R80 rows through strengthened loss/optimizer gate."""
import argparse,copy,json,math,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r80_capacity_fit import load,batch,SEED,BS
from katatank.duel_r71_isolated_lineage import read,dump,snapshot,require
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.course80_row_commitment import validate_bound_rows,validate_schedule,REGISTRY_SHA,H
from katatank.policy_target_schema import INTEGRATED_SCHEMA
from katatank.duel_provenance import identity
def clone(d):return {k:v.copy() if isinstance(v,np.ndarray) else copy.deepcopy(v) for k,v in d.items()}
def main(w,out):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out.mkdir(exist_ok=False)
 chunks,facts=load(w,w/'r80-capacity');old=read(w/'r80-capacity/b4c32/fit.json');order=read(w/'r80-capacity/sample-order.json')
 require(len(chunks)==24 and sum(len(x['seat']) for x in chunks)==580,'all original loaded rows')
 # Verify all exact scheduled selections, not just one fixture.
 start=time.perf_counter()
 for i,(j,ids) in enumerate(order):
  x=chunks[j];r=np.arange(BS);q=batch(x,np.array(ids));validate_schedule(q,r,i*8,BS);validate_bound_rows(q,x['td'][ids],r)
 elapsed=time.perf_counter()-start
 j,ids=order[0];x=chunks[j];b=batch(x,np.array(ids));td=x['td'][ids].copy();rows=np.arange(BS);torch.manual_seed(SEED);t=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD');require(snapshot(t)==old['before'],'initial original fingerprint')
 negatives={}
 def rejects(n,fn):
  before=snapshot(t)
  try:fn()
  except ValueError as e:negatives[n]=str(e);require(snapshot(t)==before,'rejected input changed optimizer or weights')
  else:raise AssertionError('tamper accepted: '+n)
 # Keep all correct assertions/receipt hashes while mutating actual tensors.
 a=clone(b);a['spatial'][0,0,0,0]+=np.float32(.25);rejects('spatial-retained-digests',lambda:loss_parts(t.model,a,td,rows))
 a=clone(b);a['global_input'][0,0]+=np.float32(.125);rejects('global-retained-digests',lambda:loss_parts(t.model,a,td,rows))
 a=td.copy();a[0,0,:]=[.5,.5,0.];require(not np.array_equal(a,td),'TD mismatch positive control');rejects('TD-valid-distribution-retained-digests',lambda:loss_parts(t.model,b,a,rows))
 a=clone(b);a['search_q_wl'][0,0]+=np.float32(.125);rejects('Q-retained-digests',lambda:loss_parts(t.model,a,td,rows))
 a=clone(b);a['course_row_ids'][0]=int((a['course_row_ids'][0]+1)%len(x['seat']));rejects('false-row-index-retained-file-sha',lambda:loss_parts(t.model,a,td,rows))
 a=clone(b);a.pop('course_row_ids');rejects('missing-original-row',lambda:loss_parts(t.model,a,td,rows))
 # Entire genuine same-game row (including self-consistent visits/processed
 # targets/TD and all legal fields) substituted while retaining the claimed
 # original row ID and original label receipt. Old gate accepts its PVT math.
 changed=list(ids);changed[0]=int((ids[0]+1)%len(x['seat']));a=batch(x,np.array(changed));a['course_row_ids'][0]=b['course_row_ids'][0]
 from katatank.policy_target_schema import validate_targets
 validate_targets(a)
 rejects('recomputed-genuine-target-and-feature-row-retained-id',lambda:loss_parts(t.model,a,x['td'][changed],rows))

 a=clone(b);a['schema']=INTEGRATED_SCHEMA;a['source']='simultaneous_marginal_search';rejects('source-relabeling-retained-course-metadata',lambda:loss_parts(t.model,a,td,rows))
 changed=list(ids);changed[0]=int((ids[0]+1)%len(x['seat']));a=batch(x,np.array(changed));validate_bound_rows(a,x['td'][changed],rows);rejects('valid-genuine-row-different-schedule',lambda:t.step(a,x['td'][changed],rows))
 # Legitimate exact order and real loss/gradient remain unchanged at first six
 # original archived updates, then verify source lock is persisted in checkpoint.
 positive=[]
 for i,(j,ids) in enumerate(order[:6],1):
  x=chunks[j];b=batch(x,np.array(ids));met=t.step(b,x['td'][ids],rows);gr={k:float(p.grad.detach().norm()) if p.grad is not None else 0. for k,p in t.model.named_parameters()};q=old['steps'][i-1]
  require(met==q['metrics'] and gr==q['gradients'],'changed original actual training update');positive.append(dict(step=i,metrics=met,gradient_fields=len(gr),gradient_exact=True))
 require(t.state['tank_course80_registry_sha']==REGISTRY_SHA,'source lock')
 p=out/'six-steps.ckpt';save_checkpoint(t,p,'b4c32');again=load_checkpoint(p,expected_config='b4c32',expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=False)
 require(again.state.get('tank_course80_registry_sha')==REGISTRY_SHA and snapshot(again)==snapshot(t),'bound checkpoint resume')
 j,ids=order[6];x=chunks[j];b=batch(x,np.array(ids));wrong=clone(b)
 for k in list(wrong):
  if k.startswith('course_'):wrong.pop(k)
 wrong['schema']=INTEGRATED_SCHEMA;wrong['source']='simultaneous_marginal_search'
 before=snapshot(again)
 try:again.step(wrong,x['td'][ids],rows)
 except ValueError as e:negatives['resumed-optimizer-source-switch']=str(e);require(snapshot(again)==before,'state changed on rejected resumed fit')
 else:raise AssertionError('resumed source switch accepted')
 dump(out/'report.json',dict(source=identity(),registry_sha=REGISTRY_SHA,source_corpus_sha=H((w/'r80-capacity/corpus.json').read_bytes()),source_order_sha=H((w/'r80-capacity/sample-order.json').read_bytes()),full_replayed_rows=sum(len(x['seat']) for x in chunks),source_games=len(chunks),schedule_steps=len(order),validated_exposures=len(order)*BS,validation_seconds=elapsed,negative_controls=negatives,actual_positive_first_steps=positive,checkpoint_sha=H(p.read_bytes()),after=snapshot(t),resumed=snapshot(again),scope='R84 source commitment gate and six-step numerical parity of actual R80 matched B4 update stream; no new full training or game. Original actual R80/R83 experiments retain historical scope.'))
 print('R84_BOUND',len(negatives),len(positive),len(order)*BS,REGISTRY_SHA)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
