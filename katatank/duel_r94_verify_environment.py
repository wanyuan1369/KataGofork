"""Run actual archived R80 rows through strengthened loss/optimizer gate."""
import argparse,copy,json,math,time,tempfile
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
 j,ids=order[0];x=chunks[j];b=batch(x,np.array(ids));td=x['td'][ids].copy();rows=np.arange(BS);torch.manual_seed(SEED);t=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD',registered_course='katatank-r80-conditional-course16-pvt-v1');require(snapshot(t)==old['before'],'initial original fingerprint')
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
  require(met==q['metrics'] and gr==q['gradients'],'changed original actual training update');positive.append(dict(step=i,metrics=met,gradient_norm_count=len(gr),gradient_norms_equal=True))
 require(t.state['tank_course80_registry_sha']==REGISTRY_SHA,'source lock')
 p=out/'six-steps.ckpt';save_checkpoint(t,p,'b4c32');again=load_checkpoint(p,expected_config='b4c32',expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=False,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=H(p.read_bytes()))
 require(again.state.get('tank_course80_registry_sha')==REGISTRY_SHA and snapshot(again)==snapshot(t),'bound checkpoint resume')
 j,ids=order[6];x=chunks[j];b=batch(x,np.array(ids));wrong=clone(b)
 for k in list(wrong):
  if k.startswith('course_'):wrong.pop(k)
 wrong['schema']=INTEGRATED_SCHEMA;wrong['source']='simultaneous_marginal_search'
 before=snapshot(again)
 try:again.step(wrong,x['td'][ids],rows)
 except ValueError as e:negatives['resumed-optimizer-source-switch']=str(e);require(snapshot(again)==before,'state changed on rejected resumed fit')
 else:raise AssertionError('resumed source switch accepted')
 # Exercise explicit zero-step lock, missing metadata/outer digest, timing and
 # genuine prior unrelated training before opening the registered course.
 old_t=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD')
 from katatank.duel_r75_conditional_fit import load as oldload,batch as oldbatch
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);(tmp/'corpus.json').write_bytes((w/'r75-fit/corpus.json').read_bytes());ox=oldload(w,tmp);xx=ox['guide'][0];ii=np.arange(BS);old_t.step(oldbatch(xx,ii),xx['td'][ii],ii)
 require(old_t.state['global_step_samples']==8,'actual prior non-course sample step')
 prior_state=snapshot(old_t);j,ids=order[1];xx=chunks[j];q=batch(xx,np.array(ids))
 try:old_t.step(q,xx['td'][ids],rows)
 except ValueError as e:negatives['actual-unrelated-trained-optimizer-midcourse']=str(e);require(snapshot(old_t)==prior_state,'rejected midcourse changed state')
 else:raise AssertionError('midcourse attachment accepted')
 j,ids=order[0];xx=chunks[j];q=batch(xx,np.array(ids));tt=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD',registered_course='katatank-r80-conditional-course16-pvt-v1')
 # Explicit required recipe prevents re-labeling even if all course metadata
 # removed before its first optimizer update.
 bad=clone(q)
 for k in list(bad):
  if k.startswith('course_'):bad.pop(k)
 bad['schema']=INTEGRATED_SCHEMA;bad['source']='simultaneous_marginal_search'
 def locked_reject(name,fn):
  before=snapshot(tt)
  try:fn()
  except ValueError as e:negatives[name]=str(e);require(snapshot(tt)==before,'negative changed trainer')
  else:raise AssertionError('bad explicit input accepted '+name)
 locked_reject('wrong-fresh-model-initialization',lambda:tt.step(q,xx['td'][ids],rows))
 torch.manual_seed(SEED);tt=TrainerStep(build_model('b4c32'),BS,lr_scale=1.,swa_period=96,optimizer_name='SGD',registered_course='katatank-r80-conditional-course16-pvt-v1')
 require(snapshot(tt)==old['before'],'exact registered fresh initializer for stripped-source negative')
 locked_reject('fresh-explicit-recipe-stripped-source',lambda:tt.step(bad,xx['td'][ids],rows))
 locked_reject('uncommitted-timing-loss-injection',lambda:tt.step(q,xx['td'][ids],rows,timing_batch={'injected':True}))
 # Fake progress from a registered but fresh object cannot move its cursor.
 tt.state['global_step_samples']=8;j,ids=order[1];xx=chunks[j];q=batch(xx,np.array(ids));locked_reject('fake-registered-sample-cursor',lambda:tt.step(q,xx['td'][ids],rows));tt.state['global_step_samples']=0
 # Remove immutable source lock from a copied real checkpoint, preserve actual
 # raw/optimizer tensors. It cannot resume via expected registry+outer bytes.
 ck=torch.load(p,map_location='cpu',weights_only=True);ck['train_state'].pop('tank_registered_binding');ck['train_state'].pop('tank_course80_registry_sha');badfile=out/'erased-lock-negative.ckpt';torch.save(ck,badfile)
 def load_reject(name,fp,**kw):
  try:load_checkpoint(fp,expected_config='b4c32',expected_batch=BS,expected_optimizer='SGD',expected_no_lr_warmup=False,**kw)
  except ValueError as e:negatives[name]=str(e)
  else:raise AssertionError('bad checkpoint accepted '+name)
 load_reject('expected-original-file-sha-rejects-tampered-lock',badfile,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=H(p.read_bytes()))
 load_reject('even-new-file-sha-cannot-omit-registry-lock',badfile,expected_registered_registry=REGISTRY_SHA,expected_file_sha256=H(badfile.read_bytes()))
 load_reject('bound-checkpoint-no-expected-registry',p,expected_file_sha256=H(p.read_bytes()))
 load_reject('expected-registry-no-external-sha',p,expected_registered_registry=REGISTRY_SHA)
 try:TrainerStep(build_model('b4c32'),BS,lr_scale=2.,swa_period=96,optimizer_name='SGD',registered_course='katatank-r80-conditional-course16-pvt-v1')
 except ValueError as e:negatives['wrong-registered-optimizer-profile']=str(e)
 else:raise AssertionError('wrong optimizer profile accepted')
 # Actual registered tuple is still valid, but optimizer groups or caches
 # changed. Reject before any new optimizer update, then restore exactly.
 j,ids=order[6];xx=chunks[j];b0=batch(xx,np.array(ids));td0=xx['td'][ids]
 def altered(name,mutate,restore):
  mutate()
  try:
   try:again.step(b0,td0,rows)
   except ValueError as ex:negatives[name]=str(ex)
   else:raise AssertionError("registered mechanics accepted "+name)
  finally:restore()
  require(snapshot(again)==snapshot(t),'restored live state differs')
 g=again.optimizer.param_groups[0];mv=g['momentum'];altered('changed-SGD-momentum',lambda:g.__setitem__('momentum',mv+.01),lambda:g.__setitem__('momentum',mv))
 wd=g['weight_decay'];altered('changed-SGD-decay',lambda:g.__setitem__('weight_decay',wd+.001),lambda:g.__setitem__('weight_decay',wd))
 group=next(x for x in again.optimizer.param_groups if len(x['params'])>1);oldparams=group['params'][:]
 altered('changed-named-param-group-order',lambda:group.__setitem__('params',list(reversed(oldparams))),lambda:group.__setitem__('params',oldparams))
 slot=next(v['momentum_buffer'] for v in again.optimizer.state.values() if 'momentum_buffer' in v);before_slot=slot.clone()
 altered('changed-live-optimizer-momentum-buffer',lambda:slot.add_(.03125),lambda:slot.copy_(before_slot))
 swa=next(again.swa_model.parameters());swa0=swa.detach().clone()
 def patch_swa():
  with torch.no_grad():swa.add_(.03125)
 def recover_swa():
  with torch.no_grad():swa.copy_(swa0)
 altered('changed-live-SWA-tensor',patch_swa,recover_swa)
 look=next(iter(again.env['lookahead_cache'].values()));look0=look.clone()
 altered('changed-live-Lookahead-cache',lambda:look.add_(.03125),lambda:look.copy_(look0))
 # Old processed sources had an auxiliary restriction before R84 inserted its
 # special row gate. Verify actual legitimate R75 rows cannot get that extra loss.
 before_old=snapshot(old_t)
 with tempfile.TemporaryDirectory() as tmp:
  tmp=Path(tmp);(tmp/'corpus.json').write_bytes((w/'r75-fit/corpus.json').read_bytes());source_rows=oldload(w,tmp);ox=source_rows['guide'][0];ii=np.arange(BS);og=oldbatch(ox,ii)
  for mode in ('auxiliary','trajectory_auxiliary','optimistic'):
   try:loss_parts(old_t.model,og,ox['td'][ii],ii,**{mode:True})
   except ValueError as e:negatives['legacy-processed-extra-'+mode]=str(e)
   else:raise AssertionError("extra legacy processed loss accepted "+mode)
 require(snapshot(old_t)==before_old,'old negative changed learner')
 # Explicit original environment scalars and references must not be
 # modified and then silently self-signed after a legal optimizer step.
 for key,val in [('swa_period_samples',48),('swa_scale',4.),('batch_size',16),('lookahead_counter',1)]:
  prev=again.env[key]
  altered('changed-env-'+key,lambda k=key,v=val:again.env.__setitem__(k,v),lambda k=key,v=prev:again.env.__setitem__(k,v))
 raw=again.env['raw_model'];altered('changed-env-raw-model-reference',lambda:again.env.__setitem__('raw_model',old_t.model),lambda:again.env.__setitem__('raw_model',raw))
 pre=again.swa_model.n_averaged.clone()
 def ns(v):
  with torch.no_grad():again.swa_model.n_averaged.copy_(v)
 altered('changed-SWA-sample-count',lambda:ns(pre+1),lambda:ns(pre))
 prev_func=again.env["get_effective_lr_scale"];correct=lambda x:1.
 altered('changed-registered-LR-function-reference',lambda:again.env.__setitem__('get_effective_lr_scale',correct),lambda:again.env.__setitem__('get_effective_lr_scale',prev_func))
 # The actual previously saved erased-two-markers negative retains the
 # independent optimizer group marker; even the legacy loader must reject it.
 ck=torch.load(p,map_location='cpu',weights_only=True);require('tank_registered_groups_sha' in ck['train_state'],'third marker exists')
 ck['train_state'].pop('tank_registered_binding');ck['train_state'].pop('tank_course80_registry_sha')
 third=out/'third-marker-negative.ckpt';torch.save(ck,third)
 load_reject('third-marker-detects-legacy-no-explicit-lock',third)
 dump(out/'report.json',dict(source=identity(),registry_sha=REGISTRY_SHA,source_corpus_sha=H((w/'r80-capacity/corpus.json').read_bytes()),source_order_sha=H((w/'r80-capacity/sample-order.json').read_bytes()),full_replayed_rows=sum(len(x['seat']) for x in chunks),source_games=len(chunks),schedule_steps=len(order),validated_exposures=len(order)*BS,validation_seconds=elapsed,negative_controls=negatives,actual_positive_first_steps=positive,checkpoint_sha=H(p.read_bytes()),after=snapshot(t),resumed=snapshot(again),scope='R94 fixed registered execution refs and actual SWA/Lookahead sample relation, partial erased-lock marker detection, previous R91 source/mechanics and actual original six loss/norm parity. Generic fully stripped or arbitrary code modification not secured; no strength claim.'))
 print('R94_BOUND',len(negatives),len(positive),len(order)*BS,REGISTRY_SHA)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
