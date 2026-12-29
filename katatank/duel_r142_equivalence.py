"""Actual original vs opt-in R142 equivalent single steps and 12-step sequence."""
import argparse,hashlib,json,time,statistics
from pathlib import Path
import numpy as np,torch
import katatank.trainer_step as trainer
import katatank.policy_target_schema as policy
from katatank.duel_verified_batch import VerifiedCorpus,VerifiedBatchContext,TRUST,check_rows,require_loss_ticket
from katatank.duel_r142_profile import tensor_map,ms
from katatank.checkpoint import load_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.duel_provenance import identity
from katatank.duel_r139_fit import row_sha
from katatank.registered_mechanics import group_spec
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def put(p,x):p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')
def new(base):
 torch.manual_seed(1421229);np.random.seed(1421229);p=base/'R107/private/r71-isolated-lineage/711228-init.ckpt';t=trainer.TrainerStep(load_checkpoint(p,expected_file_sha256=TRUST['parent_ck_sha']).model,8,swa_period=96,research_no_lr_warmup=True)
 assert model_fingerprint(t.model)==TRUST['parent_fp'] and t.state['global_step_samples']==0 and not t.optimizer.state and int(t.swa_model.n_averaged)==0
 return t
def tensors(t):
 return dict(model=tensor_map(t.model.state_dict().items()),grad=tensor_map((n,p.grad) for n,p in t.model.named_parameters()),optimizer=optimizer_digest(t.optimizer.state_dict()),swa=tensor_map(t.swa_model.state_dict().items()),lookahead=tensor_map((n,t.env['lookahead_cache'][p]) for n,p in t.model.named_parameters()),lr=[float(x['lr']) for x in t.optimizer.param_groups],wd=[float(x['weight_decay']) for x in t.optimizer.param_groups],samples=t.state['global_step_samples'],lookahead_counter=t.env['lookahead_counter'],swa_n=int(t.swa_model.n_averaged),momentum_slots=len(t.optimizer.state),optimizer_group_hash=group_spec(t),lookahead_alpha=t.env['lookahead_alpha'],swa_accum=t.state['swa_sample_accum'],swa_scale=t.env['swa_scale'])
def actual_step(corpus,t,index,ctx=None):
 import katago.train.trainloop_helpers as helper
 g,ids=corpus.order(index);data,td=corpus.data(g);rows=np.asarray(ids,np.int64)
 if ctx is not None:
    d0,t0,r0=ctx.next_batch();assert d0 is data and t0 is td and np.array_equal(r0,rows)
 counts={'validate':0,'begin':0};timing={'validate':0.,'begin':0.,'preclip_capture':0.};preclip=None
 ov=policy.validate_targets;ob=VerifiedBatchContext.begin;oc=helper.clip_gradients_and_record
 def validate(*a,**kw):
    st=time.perf_counter_ns();counts['validate']+=1
    try:return ov(*a,**kw)
    finally:timing['validate']+=ms(time.perf_counter_ns()-st)
 def begin(*a,**kw):
    st=time.perf_counter_ns();counts['begin']+=1
    try:return ob(*a,**kw)
    finally:timing['begin']+=ms(time.perf_counter_ns()-st)
 def clip(*a,**kw):
    nonlocal preclip
    st=time.perf_counter_ns();preclip=tensor_map((n,p.grad) for n,p in t.model.named_parameters());timing['preclip_capture']+=ms(time.perf_counter_ns()-st);return oc(*a,**kw)
 try:
    policy.validate_targets=validate;VerifiedBatchContext.begin=begin;helper.clip_gradients_and_record=clip
    st=time.perf_counter_ns()
    if ctx is None:assert all(row_sha(data,td,k)==corpus._commits[g][k] for k in ids)
    row_ms=ms(time.perf_counter_ns()-st);st=time.perf_counter_ns()
    result=t.step(data,td,rows,verified_context=ctx)
    step_ms=ms(time.perf_counter_ns()-st)
 finally:
    policy.validate_targets=ov;VerifiedBatchContext.begin=ob;helper.clip_gradients_and_record=oc
 assert preclip is not None and counts==({'validate':1,'begin':0} if ctx is None else {'validate':0,'begin':1})
 return dict(game=g,rows=ids,offset=index,metric=result,tensor=tensors(t),preclip_grad=preclip,clock_ms=dict(row_hash=row_ms,step=step_ms,total=row_ms+step_ms,net_of_preclip_measurement=row_ms+step_ms-timing['preclip_capture'],**timing),calls=counts)
def cmp(a,b):
 for key in ('game','rows','offset','metric','tensor','preclip_grad'):assert a[key]==b[key],key
def neg(base,out,corpus,auth,authsha):
 results=[]
 def deny(name,fn,which=None):
    which=t if which is None else which;snapshot=tensors(which);oldloss=trainer.loss_parts;oldstep=which.optimizer.step;calls={'loss':0,'optimizer':0}
    def counted_loss(*a,**kw):
       calls['loss']+=1;return oldloss(*a,**kw)
    def counted_step(*a,**kw):
       calls['optimizer']+=1;return oldstep(*a,**kw)
    try:
       trainer.loss_parts=counted_loss;which.optimizer.step=counted_step
       try:fn()
       except (ValueError,TypeError,FileNotFoundError) as e:error=str(e);kind=type(e).__name__
       else:raise AssertionError('negative accepted '+name)
    finally:trainer.loss_parts=oldloss;which.optimizer.step=oldstep
    assert calls=={'loss':0,'optimizer':0} and snapshot==tensors(which),(name,calls)
    results.append(dict(name=name,error=error,type=kind,before_loss=True,before_optimizer=True,tensors_unchanged=True))
 t=new(base);ctx=corpus.bind(t,offset=0,limit=1);before=tensors(t);data,td,rows=ctx.next_batch();g,ids=corpus.order(0)
 deny('no-authorization-receipt',lambda:VerifiedCorpus(base,out/'no-authorized.json',authsha))
 d=json.loads(auth.read_text());d['trust']['independent_review_sha']='0'*64;wrong=out/'negative-wrong-receipt.json';put(wrong,d)
 deny('wrong-receipt-given-wrong-expected-hash',lambda:VerifiedCorpus(base,wrong,authsha))
 deny('wrong-receipt-self-hash-not-trusted',lambda:VerifiedCorpus(base,wrong,sha(wrong)))
 deny('unverified-context-object',lambda:t.step(data,td,rows,verified_context=object()))
 def mutate_mapping():data['schema']='forged'
 deny('tamper-map-readonly',mutate_mapping)
 deny('tamper-feature-writeable-flag',lambda:data['spatial'].setflags(write=True))
 deny('tamper-TD-writeable-flag',lambda:td.setflags(write=True))
 fake=dict(data);fake['schema']='katatank-fake';deny('wrong-schema',lambda:check_rows(fake,td,rows,corpus._commits[g]));deny('wrong-schema-identity',lambda:t.step(fake,td,rows,verified_context=ctx))
 for name in ('spatial','global_input','legal','search_visits','target_normalized','target_int16','terminal_points','seat','tick'):
    d0=dict(data);arr=copy_arr=np.array(data[name],copy=True)
    k=int(rows[0]);idx=(0,) if name=='terminal_points' else (k,)+(0,)*(arr.ndim-1)
    if name=='terminal_points':arr[:]=100-arr
    elif name=='seat':arr[idx]=1-arr[idx]
    elif arr.dtype==np.bool_:arr[idx]=not arr[idx]
    else:arr[idx]+=1
    d0[name]=arr
    deny('changed-row-'+name,lambda x=d0:check_rows(x,td,rows,corpus._commits[g]))
    deny('changed-dataset-'+name,lambda x=d0:t.step(x,td,rows,verified_context=ctx))
 t0=np.array(td,copy=True);t0[int(rows[0]),0,0]+=.01
 deny('changed-TD-row',lambda:check_rows(data,t0,rows,corpus._commits[g]));deny('changed-TD-identity',lambda:t.step(data,t0,rows,verified_context=ctx))
 deny('wrong-row-order',lambda:t.step(data,td,rows[::-1].copy(),verified_context=ctx))
 dup=rows.copy();dup[1]=dup[0];deny('wrong-duplicate-row',lambda:t.step(data,td,dup,verified_context=ctx))
 outrow=rows.copy();outrow[0]=len(td);deny('out-of-range-row',lambda:t.step(data,td,outrow,verified_context=ctx))
 deny('wrong-row-dtype',lambda:t.step(data,td,rows.astype(np.int32),verified_context=ctx))
 other,otd=corpus.data(0 if g!=0 else 2);deny('cross-data',lambda:t.step(other,otd,rows,verified_context=ctx))
 deny('copied-identical-data-not-bound',lambda:t.step(dict(data),td,rows,verified_context=ctx))
 deny('copied-identical-TD-not-bound',lambda:t.step(data,np.array(td,copy=True),rows,verified_context=ctx))
 deny('timing-loss-not-approved',lambda:t.step(data,td,rows,verified_context=ctx,timing_batch=object()))
 t0=new(base);deny('wrong-trainer',lambda:t0.step(data,td,rows,verified_context=ctx),t0)
 deny('forged-loss-ticket',lambda:require_loss_ticket(object(),t.model,data,td,rows))
 authbytes=auth.read_bytes();auth.write_bytes(authbytes+b'\n')
 try:deny('stale-authorization',lambda:t.step(data,td,rows,verified_context=ctx))
 finally:auth.write_bytes(authbytes)
 lr=t.optimizer.param_groups[0]['lr'];t.optimizer.param_groups[0]['lr']=lr*.9
 try:deny('unexpected-optimizer-LR',lambda:t.step(data,td,rows,verified_context=ctx))
 finally:t.optimizer.param_groups[0]['lr']=lr
 # Reproduce independent ordinary misuse cases through the real step
 # boundary. Counters prove no loss/optimizer call at all, not merely an
 # exception after weight update. Compare exact tampered state before/after
 # rejection, then restore only the deliberate external mutation.
 def deny_before_loss(name,fn,which=t):
    snapshot=tensors(which);oldloss=trainer.loss_parts;oldstep=which.optimizer.step;calls={'loss':0,'optimizer':0}
    def badloss(*a,**kw):
       calls['loss']+=1;return oldloss(*a,**kw)
    def badstep(*a,**kw):
       calls['optimizer']+=1;return oldstep(*a,**kw)
    try:
       trainer.loss_parts=badloss;which.optimizer.step=badstep
       try:fn()
       except ValueError as e:error=str(e)
       else:raise AssertionError('mechanics negative accepted '+name)
    finally:trainer.loss_parts=oldloss;which.optimizer.step=oldstep
    assert calls=={'loss':0,'optimizer':0} and snapshot==tensors(which),(name,calls)
    results.append(dict(name=name,error=error,type='ValueError',before_loss=True,before_optimizer=True,tensors_unchanged=True))
 def altered(name,change,undo):
    change()
    try:deny_before_loss(name,lambda:t.step(data,td,rows,verified_context=ctx))
    finally:undo()
    assert before==tensors(t)
 deny_before_loss('mechanics-direct-constructor-offset3-limit13',lambda:VerifiedBatchContext(corpus,t,3,13,_token=corpus._bind_token))
 deny_before_loss('mechanics-direct-constructor-no-token',lambda:VerifiedBatchContext(corpus,t,0,1))
 g=t.optimizer.param_groups[0];momentum=g['momentum']
 altered('mechanics-SGD-momentum-.8',lambda:g.__setitem__('momentum',.8),lambda:g.__setitem__('momentum',momentum))
 alpha=t.env['lookahead_alpha'];altered('mechanics-lookahead-alpha-.4',lambda:t.env.__setitem__('lookahead_alpha',.4),lambda:t.env.__setitem__('lookahead_alpha',alpha))
 accum=t.state['swa_sample_accum'];altered('mechanics-SWA-accum-8',lambda:t.state.__setitem__('swa_sample_accum',8),lambda:t.state.__setitem__('swa_sample_accum',accum))
 scale=t.env['swa_scale'];altered('mechanics-SWA-scale-4',lambda:t.env.__setitem__('swa_scale',4.),lambda:t.env.__setitem__('swa_scale',scale))
 def tensor_mutation(name,x):
    snapshot=x.detach().clone()
    def m():
       with torch.no_grad():x.reshape(-1)[0].add_(.125)
    def u():
       with torch.no_grad():x.copy_(snapshot)
    altered(name,m,u)
 tensor_mutation('mechanics-lookahead-cache-value',next(iter(t.env['lookahead_cache'].values())))
 tensor_mutation('mechanics-bound-model-weight',next(t.model.parameters()))
 tensor_mutation('mechanics-bound-SWA-weight',next(t.swa_model.parameters()))
 group=next(x for x in t.optimizer.param_groups if len(x['params'])>1);params=group['params']
 altered('mechanics-optimizer-param-order',lambda:group.__setitem__('params',list(reversed(params))),lambda:group.__setitem__('params',params))
 # Also close pre-bind self-signing of a different otherwise-fresh profile.
 fresh=new(base);fresh.optimizer.param_groups[0]['momentum']=.8
 deny_before_loss('mechanics-before-bind-momentum',lambda:corpus.bind(fresh,offset=0,limit=1),fresh)
 fresh2=new(base)
 with torch.no_grad():next(fresh2.swa_model.parameters()).reshape(-1)[0].add_(.125)
 deny_before_loss('mechanics-before-bind-SWA',lambda:corpus.bind(fresh2,offset=0,limit=1),fresh2)
 def try_fresh_step(fresh):
    admitted=corpus.bind(fresh,offset=0,limit=1)
    d,v,r=admitted.next_batch()
    fresh.step(d,v,r,verified_context=admitted)
 fresh3=new(base);fresh3.swa_model.avg_fn=lambda a,b,n:b
 deny_before_loss('mechanics-before-bind-SWA-avg-fn',lambda:try_fresh_step(fresh3),fresh3)
 fresh4=new(base);fresh4.swa_model.use_buffers=True
 deny_before_loss('mechanics-before-bind-SWA-use-buffers',lambda:try_fresh_step(fresh4),fresh4)
 fresh5=new(base);fresh5.env['new_factor']=.25
 deny_before_loss('mechanics-before-bind-SWA-new-factor',lambda:try_fresh_step(fresh5),fresh5)
 factor=t.env['new_factor'];altered('mechanics-bound-SWA-new-factor',lambda:t.env.__setitem__('new_factor',.25),lambda:t.env.__setitem__('new_factor',factor))

 assert before==tensors(t)
 stale=corpus.bind(t,offset=0,limit=1)
 first=actual_step(corpus,t,0,ctx)
 deny('exhausted-context-replay',lambda:t.step(data,td,rows,verified_context=ctx))
 deny('stale-other-context-cursor',lambda:t.step(data,td,rows,verified_context=stale))
 stale.close();deny('closed-context',lambda:t.step(data,td,rows,verified_context=stale))
 put(out/'negatives.json',dict(facts=results,unchanged_before_positive=True,only_one_intended_positive_update=t.state['global_step_samples']==8))
 return results
def main(base,out,auth,authsha):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);assert not identity()['dirty']
 corpus=VerifiedCorpus(base,auth,authsha);put(out/'admission.json',dict(source=identity(),authorization_sha=authsha,trust=TRUST,admission_ms=corpus.admission_ms,facts=corpus.facts))
 print('R142_ADMISSION',corpus.admission_ms,flush=True)
 pairs=[]
 for offset in (2,0):
    for rep in range(3):
      got={}
      for mode in (('original','opt') if rep%2==0 else ('opt','original')):
       t=new(base);ctx=corpus.bind(t,offset=offset,limit=1) if mode=='opt' else None;got[mode]=actual_step(corpus,t,offset,ctx)
       put(out/f'offset-{offset}-rep-{rep}-{mode}.json',got[mode])
      cmp(got['original'],got['opt']);pairs.append(dict(offset=offset,rep=rep,original=got['original']['clock_ms'],opt=got['opt']['clock_ms'],exact=True))
      print('R142_PAIR',offset,rep,got['original']['clock_ms']['total'],got['opt']['clock_ms']['total'],flush=True)
 # Same original first 12 registered batches, real Lookahead and SWA events.
 baseline=new(base);candidate=new(base);ctx=corpus.bind(candidate,offset=0,limit=12);seq=[]
 for i in range(12):
    a=actual_step(corpus,baseline,i);b=actual_step(corpus,candidate,i,ctx);cmp(a,b);put(out/f'seq-{i}-original.json',a);put(out/f'seq-{i}-opt.json',b)
    seq.append(dict(step=i,game=a['game'],rows=a['rows'],original=a['clock_ms'],opt=b['clock_ms'],exact=True,lookahead=a['tensor']['lookahead_counter'],swa_n=a['tensor']['swa_n']))
 assert seq[5]['lookahead']==0 and seq[11]['lookahead']==0 and seq[11]['swa_n']==1
 print('R142_SEQUENCE',sum(q['original']['total'] for q in seq),sum(q['opt']['total'] for q in seq),flush=True)
 negatives=neg(base,out,corpus,auth,authsha)
 stats=[]
 for offset in (2,0):
    q=[x for x in pairs if x['offset']==offset];warm=q[1:];m=lambda key,subset:statistics.median(x[key]['total'] for x in subset)
    stats.append(dict(offset=offset,original_median_ms=m('original',q),opt_median_ms=m('opt',q),original_warm_median_ms=m('original',warm),opt_warm_median_ms=m('opt',warm),original_validate_median_ms=statistics.median(x['original']['validate'] for x in q),opt_context_median_ms=statistics.median(x['opt']['begin'] for x in q),first_pair=dict(original=q[0]['original'],opt=q[0]['opt'])))
 put(out/'report.json',dict(source=identity(),authorization_sha=authsha,trust=TRUST,admission_sha=sha(out/'admission.json'),repeated_pairs=pairs,stats=stats,sequence=seq,sequence_original_ms=sum(q['original']['total'] for q in seq),sequence_opt_ms=sum(q['opt']['total'] for q in seq),negatives=len(negatives),mechanics_before_loss_negatives=sum(bool(x.get('before_loss')) and x['name'].startswith('mechanics-') for x in negatives),all_before_loss_negatives=sum(bool(x.get('before_loss')) for x in negatives),negative_sha=sha(out/'negatives.json'),scope='Original mathematical PVT unchanged; all actual registered loss, preclip+postclip gradient, model/SWA/Lookahead tensor bytes, SGD momentum and LR/WD equal at each tested update. Trusted process immutable bytes object only, no malicious in-process defense. Six fresh pairs + 12 exact scheduled steps, no real new training candidate; optimization optional and original default retained.'))
 print('R142_DONE',stats,'negatives',len(negatives),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--authorization',type=Path,required=True);p.add_argument('--expected-authorization-sha',required=True);a=p.parse_args();main(a.base,a.out,a.authorization,a.expected_authorization_sha)
