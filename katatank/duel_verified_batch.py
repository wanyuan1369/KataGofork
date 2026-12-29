"""Opt-in R142 trusted immutable batch admission, original PVT only.
Trusted process/external fixed digest scope; not a security boundary against
arbitrary hostile Python or process-memory mutation. Default learner unchanged.
"""
import hashlib,json,time,tempfile,types
from pathlib import Path
from types import MappingProxyType
import numpy as np
from katatank.duel_r139_fit import row_sha,ROW_FIELDS,loads,same,PAIRS,ROWS
from katatank.policy_target_schema import validate_targets
from katatank.td_targets import build_td,targets
from katatank.trajectory import model_fingerprint
from katatank.nn_features import FEATURE_SCHEMA
from katatank.duel_provenance import identity
from katatank.registered_mechanics import group_spec,environment_contract,live_digest
TRUST={
 'registration_sha':'e13512c2ca8a74cfdfdaebd2498166af4985209ee92dabcc4c8de58db4530bc5',
 'independent_review_sha':'3b7629da585da6679de1e3e0cee2b36fec2c7b5d42d89e052b0c189538e6b71a',
 'row_registry_sha':'445587047435e77d12dee80347db1dd75cf181103c5ce91d9e4dc08430684def',
 'order_sha':'e81debe0436cbdde37e208b802bcb7aa53021b4898c015968397bf2a5f7d3b5d',
 'profile_sha':'4ae0b2a64f0e16893ffc71ce3871b722f8026c3d4055549bf98a956714546f27',
 'parent_ck_sha':'d5a19454b1dd63ad96cd2c784a11505801853024b19add907e73520955e28f66',
 'parent_fp':'db4876713795a7196eab5df78e99fa586ab5e4774b7feeb248fb59cf6205c0c5',
 'source_course_reg_sha':'f1e4ba5fc46228b008d72a74f16ab18e8c524b4faedde88b4948ffffe451102e'
}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(ok,why):
 if not ok:raise ValueError('R142 verified context '+why)
def freeze_array(x):
 a=np.ascontiguousarray(x)
 # Immutable bytes owner (not just flipping a writable flag on mutable memory).
 b=np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)
 need(not b.flags.writeable,'array not readonly')
 return b
def require_schema(data):
 need(FEATURE_SCHEMA=='katatank-public-subcell-v2' and data.get('schema')=='katatank-search-policy-target-v2' and data.get('source')=='simultaneous_marginal_search','unsupported schema/source/profile')
def check_rows(data,td,ids,commitment):
 require_schema(data)
 need(type(ids) is np.ndarray and ids.dtype==np.int64 and ids.shape==(8,),'row dtype/shape')
 need(bool(np.all((ids>=0)&(ids<len(commitment)))),'row out of range')
 need(len(data['tick'])==len(td)==len(commitment),'dataset length')
 for k in ids:
    need(row_sha(data,td,int(k))==commitment[int(k)],'row payload hash mismatch')
def require_original_swa(t,code):
 # The pinned source is exec-compiled at module scope: new_factor is a
 # global in the trainer environment, not a Python closure cell.
 fn=t.swa_model.avg_fn
 need(type(fn) is types.FunctionType and fn.__code__==code and fn.__closure__ is None and fn.__defaults__ is None and fn.__kwdefaults__ is None and fn.__globals__ is t.env and t.env.get('ema_avg') is fn and type(t.env.get('new_factor')) is float and t.env['new_factor']==1.0/8.0 and t.swa_model.multi_avg_fn is None and t.swa_model.use_buffers is False,'original SWA averaging function/environment/buffer scope')
class VerifiedCorpus:
 def __init__(self,base,authorization,expected_authorization_sha):
    st=time.perf_counter_ns();base=Path(base);authorization=Path(authorization)
    need(digest(authorization)==expected_authorization_sha,'authorization receipt digest mismatch')
    auth=read(authorization);need(auth.get('approved_profile_test') is True and auth.get('source')==identity() and auth.get('trust')==TRUST and auth.get('allowed_diagnostic_offsets')==[0,2] and auth.get('allowed_max_steps')==12,'authorization scope')
    r139=base/'r139-fit';r135=base/'r135-mixed-course';ar=base/'r135-course-independent-audit';profile=base/'r142-profile/report.json'
    files={r139/'registration.json':'registration_sha',r139/'row-registry.json':'row_registry_sha',r139/'order.json':'order_sha',ar/'report.json':'independent_review_sha',profile:'profile_sha',r135/'registration.json':'source_course_reg_sha',base/'R107/private/r71-isolated-lineage/711228-init.ckpt':'parent_ck_sha'}
    need(all(digest(path)==TRUST[field] for path,field in files.items()),'external source receipt mismatch')
    r=read(r139/'registration.json');a=read(ar/'report.json');cr=read(r135/'registration.json')
    need(r['independent_review_sha']==TRUST['independent_review_sha'] and r['course_reg_sha']==TRUST['source_course_reg_sha'] and r['parent_ck_sha']==TRUST['parent_ck_sha'] and r['parent_fp']==TRUST['parent_fp'] and r['row_registry_sha']==TRUST['row_registry_sha'] and r['order_sha']==TRUST['order_sha'],'registration binding')
    need(a['source']==cr['source'] and a['registration_sha']==r['course_reg_sha'] and a['all_games']['rows']==7656 and a['unique_games']['rows']==3828 and all(x['all_npz_array_sha_and_td_exact'] for x in a['pairs']),'independent full evidence')
    need(all(digest(ar/name)==h for name,h in a['source_files'].items()),'independent source artifact')
    rowregistry=read(r139/'row-registry.json');need(tuple(rowregistry['fields'])==tuple(ROW_FIELDS),'row field manifest')
    commits=tuple(tuple(x) for x in rowregistry['rows']);order=tuple((int(g),tuple(ids)) for g,ids in read(r139/'order.json'))
    need(len(order)==1344 and len(commits)==4 and all(len(ids)==8 and 0<=g<4 and all(type(k)==int and 0<=k<ROWS[g] for k in ids) for g,ids in order),'fixed schedule')
    need(all(set(k for gg,ids in order if gg==g for k in ids)==set(range(ROWS[g])) for g in range(4)),'schedule coverage')
    sets=[];facts=[]
    with tempfile.TemporaryDirectory() as tmp:
      tdlib=build_td(Path(tmp))
      for g,(rep,dup) in enumerate(PAIRS):
       q=r['source_rows'][g];need(q['representative']==rep and q['duplicate']==dup and q['rows']==ROWS[g],'source role binding')
       pp=[r135/str(rep),r135/str(dup)]
       for idx,path in zip((rep,dup),pp,strict=True):
        need(all(digest(path/f)==h for f,h in q['reports'][str(idx)].items()),'source file digest')
       d,b=loads(pp[0]),loads(pp[1]);td=np.load(pp[0]/'td.npy',allow_pickle=False);other=np.load(pp[1]/'td.npy',allow_pickle=False)
       need(same(d,b) and np.array_equal(td,other) and len(td)==ROWS[g],'paired data/TD equality')
       require_schema(d);validate_targets(d);need(np.array_equal(targets(tdlib,d,361),td),'original TD recomputation')
       need(all(row_sha(d,td,k)==commits[g][k] for k in range(len(td))),'whole source row commitment')
       imm=MappingProxyType({k:freeze_array(v) if isinstance(v,np.ndarray) else v for k,v in d.items()});itd=freeze_array(td)
       need(all(row_sha(imm,itd,k)==commits[g][k] for k in range(len(itd))),'immutable byte copy mismatch')
       sets.append((imm,itd));facts.append(dict(game=g,representative=rep,rows=len(td),full_validate=True,td_recomputed=True,all_row_hashes=True,readonly=True))
    # Independently derive the exact original fresh mechanics from the frozen
    # authorized checkpoint and existing constructor (zero optimizer steps).
    from katatank.checkpoint import load_checkpoint
    from katatank.trainer_step import TrainerStep
    ck=base/'R107/private/r71-isolated-lineage/711228-init.ckpt'
    oracle=TrainerStep(load_checkpoint(ck,expected_file_sha256=TRUST['parent_ck_sha']).model,8,swa_period=96,research_no_lr_warmup=True)
    need(oracle.state['global_step_samples']==0 and not oracle.optimizer.state and model_fingerprint(oracle.model)==TRUST['parent_fp'],'fresh mechanic witness')
    self._swa_code=oracle.swa_model.avg_fn.__code__;require_original_swa(oracle,self._swa_code)
    environment_contract(oracle);self._initial_group=group_spec(oracle);self._initial_live=live_digest(oracle);self._bind_token=object()
    self._sets=tuple(sets);self._commits=commits;self._order=order;self.auth_sha=expected_authorization_sha;self.auth_path=authorization.resolve();self.facts=tuple(facts);self.admission_ms=(time.perf_counter_ns()-st)/1e6
 def data(self,g):return self._sets[g]
 def order(self,idx):return self._order[idx]
 def bind(self,trainer,*,offset=0,limit=12):
    need(type(offset)==int and type(limit)==int and (offset,limit) in ((0,12),(0,1),(2,1)),'diagnostic offset/limit')
    return VerifiedBatchContext(self,trainer,offset,limit,_token=self._bind_token)
class _Ticket:
 def __init__(self,ctx,model,data,td,rows,step):
    self.ctx=ctx;self.model=model;self.data=data;self.td=td;self.rows=rows;self.step=step;self.used=False
class VerifiedBatchContext:
 def __init__(self,corpus,trainer,offset,limit,*,_token=None):
    import torch
    need(type(corpus) is VerifiedCorpus and _token is corpus._bind_token and type(offset)==int and type(limit)==int and (offset,limit) in ((0,12),(0,1),(2,1)),'use authorized bind and exact diagnostic scope')
    need(type(corpus) is VerifiedCorpus and trainer.state['global_step_samples']==0 and model_fingerprint(trainer.model)==TRUST['parent_fp'],'fresh bound model')
    need(trainer.batch_size==8 and trainer.lr_scale==1 and trainer.optimizer_name=='SGD' and isinstance(trainer.optimizer,torch.optim.SGD) and not trainer.optimizer.state and trainer.env['optimizer'] is trainer.optimizer and trainer.env['lookahead_k']==6 and trainer.env['lookahead_counter']==0 and trainer.swa_model is not None and trainer.swa_period==96 and int(trainer.swa_model.n_averaged)==0 and trainer.research_no_lr_warmup and trainer.env['no_lr_warmup'] and trainer.registered_course is None and not any((trainer.adaptive,trainer.auxiliary,trainer.trajectory_auxiliary,trainer.optimistic,trainer.processed_player_soft,trainer.processed_joint_opponent)),'trainer/profile scope')
    require_original_swa(trainer,corpus._swa_code)
    refs=environment_contract(trainer);group=group_spec(trainer);live=live_digest(trainer)
    need(group==corpus._initial_group and live==corpus._initial_live,'fresh original full optimizer/model/SWA/cache mismatch')
    self._corpus=corpus;self._trainer=trainer;self._offset=offset;self._limit=limit;self._scope=(offset,limit);self._cursor=0;self._pending=None;self._closed=False
    self._group=group;self._live=live;self._env_refs=refs;self._objects=(trainer.model,trainer.optimizer,trainer.swa_model,trainer.env['lookahead_cache'],trainer.swa_model.module,trainer.swa_model.avg_fn,trainer.swa_model.multi_avg_fn);self._swa_use_buffers=trainer.swa_model.use_buffers
 def _mechanics(self,t,*,updating=False):
    need((self._offset,self._limit)==self._scope and self._scope in ((0,12),(0,1),(2,1)),'changed diagnostic scope')
    require_original_swa(t,self._corpus._swa_code)
    refs=environment_contract(t);need(all(x is y for x,y in zip(refs,self._env_refs)),'original execution references changed')
    objs=(t.model,t.optimizer,t.swa_model,t.env['lookahead_cache'],t.swa_model.module,t.swa_model.avg_fn,t.swa_model.multi_avg_fn)
    need(all(x is y for x,y in zip(objs,self._objects)) and t.swa_model.use_buffers==self._swa_use_buffers,'original object/cache/SWA callback identity changed')
    need(group_spec(t)==self._group,'optimizer ordered groups/options changed')
    live=live_digest(t)
    if updating:self._live=live
    else:need(live==self._live,'model/optimizer/SWA/Lookahead live state changed')
 def close(self):self._closed=True
 def next_batch(self):
    need(not self._closed and self._cursor<self._limit,'closed/exhausted')
    g,ids=self._corpus.order(self._offset+self._cursor);data,td=self._corpus.data(g);return data,td,np.asarray(ids,np.int64)
 def begin(self,trainer,data,td,rows,timing_batch):
    need(not self._closed and self._pending is None and self._cursor<self._limit and trainer is self._trainer and timing_batch is None,'unbound/closed/pending/wrong trainer')
    need(trainer.state['global_step_samples']==8*self._cursor and trainer.env['lookahead_counter']==self._cursor%6 and int(trainer.swa_model.n_averaged)==self._cursor//12,'stale step cursor')
    need(digest(self._corpus.auth_path)==self._corpus.auth_sha,'stale authorization digest')
    need(trainer.batch_size==8 and trainer.lr_scale==1 and trainer.optimizer_name=='SGD','optimizer profile changed');self._mechanics(trainer)
    need(trainer.research_no_lr_warmup and trainer.env['no_lr_warmup'] and trainer.registered_course is None and trainer.env['optimizer'] is trainer.optimizer and trainer.swa_period==96 and not any((trainer.adaptive,trainer.auxiliary,trainer.trajectory_auxiliary,trainer.optimistic,trainer.processed_player_soft,trainer.processed_joint_opponent)),'changed trainer profile')
    g,ids=self._corpus.order(self._offset+self._cursor);expected,t0=self._corpus.data(g)
    need(data is expected and td is t0,'cross dataset/TD identity')
    need(type(data) is MappingProxyType and all(not v.flags.writeable for v in data.values() if isinstance(v,np.ndarray)) and not td.flags.writeable,'mutable arrays')
    need(type(rows) is np.ndarray and rows.dtype==np.int64 and rows.shape==(8,) and tuple(rows)==ids,'fixed row order mismatch')
    check_rows(data,td,rows,self._corpus._commits[g]);ticket=_Ticket(self,trainer.model,data,td,rows,self._cursor);self._pending=ticket;return ticket
 def finish(self,ticket,trainer):
    need(not self._closed and ticket is self._pending and trainer is self._trainer and ticket.used and trainer.state['global_step_samples']==8*(self._cursor+1),'step completion mismatch')
    self._mechanics(trainer,updating=True);self._cursor+=1;self._pending=None
def require_loss_ticket(ticket,model,data,td,rows,*,unsupported=False):
 need(type(ticket) is _Ticket and not unsupported,'unverified loss call')
 ctx=ticket.ctx
 need(type(ctx) is VerifiedBatchContext and ctx._pending is ticket and not ctx._closed and not ticket.used and ticket.model is model and data is ticket.data and td is ticket.td and rows is ticket.rows and ticket.step==ctx._cursor,'stale/wrong loss ticket')
 g,ids=ctx._corpus.order(ctx._offset+ctx._cursor);need(tuple(rows)==ids,'row changed between admission/loss')
 require_schema(data);ticket.used=True
