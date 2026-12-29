"""Explicit one-seat conditional PVT scope. Trusted fixed receipt and exact row payload.
No opponent policy targets; no generic relabeling or automatic receipt trust.
"""
import hashlib,json,math
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import numpy as np
SCHEMA='katatank-r137-one-seat-responsive-pvt-v1'
SOURCE='r137_own_public_continuous_response_search'
MARKER='r137_scope'
BUDGET=8
CTX=ContextVar('r137_explicit_verified_scope',default=None)
FIELDS={'tick','seat','spatial','global_input','legal','cell','prep','search_visits','search_q_wl','chosen','root_wl','root_nr','target_weights','target_utilities','target_priors','target_normalized','target_int16','target_scales','target_weight_sq','target_utility_sq'}
META={'schema','source','hero_seat','terminal_points','target_profile','target_cpuct','target_coverage_profile',MARKER}
def sh(b):return hashlib.sha256(b).hexdigest()
def payload_hash(data):
 h=hashlib.sha256();h.update(b'R137-typed-canonical-payload-v1\0')
 for k,v in sorted(data.items()):
  name=k.encode();h.update(len(name).to_bytes(4,'big')+name)
  if isinstance(v,np.ndarray):
   a=np.ascontiguousarray(v);d=json.dumps([a.dtype.str,list(a.shape)],separators=(',',':')).encode();b=a.tobytes();h.update(b'A'+len(d).to_bytes(4,'big')+d+len(b).to_bytes(8,'big')+b)
  else:
   b=json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode();h.update(b'J'+len(b).to_bytes(8,'big')+b)
 return h.hexdigest()
def td_hash(td):return payload_hash({'td':td})
def structural(data):
 from katatank.nn_features import ACTION_COUNT,SPATIAL,GLOBAL,POS_LEN
 from katatank.policy_target_schema import LCB_PROFILE
 if set(data)!=FIELDS|META or data.get('schema')!=SCHEMA or data.get('source')!=SOURCE:raise ValueError('R137 exact single-hero source/fields')
 hero=data['hero_seat'];v=data['search_visits'];n=len(v);legal=data['legal'];points=data['terminal_points'];mark=data[MARKER]
 if not isinstance(mark,str) or len(mark)!=64 or any(c not in '0123456789abcdef' for c in mark) or hero not in (0,1) or not n or data['target_profile']!=LCB_PROFILE or data['target_cpuct']!=1.1 or data['target_coverage_profile']!='upstream-selfplay1-coverage-diagnostic':raise ValueError('R137 identity/profile')
 if not isinstance(points,np.ndarray) or points.shape!=(2,) or points.dtype!=np.float32 or not np.isin(points,[0.,50.,100.]).all() or points.sum()!=100.:raise ValueError('R137 actual terminal points required')
 if data['seat'].shape!=(n,) or not np.all(data['seat']==hero) or not np.array_equal(data['tick'],np.arange(n)*4) or not np.array_equal(data['prep'],data['tick']<60):raise ValueError('R137 every contiguous actual hero prep/battle root')
 if data['spatial'].shape!=(n,SPATIAL,POS_LEN,POS_LEN) or data['global_input'].shape!=(n,GLOBAL) or data['cell'].shape!=(n,) or data['cell'].min()<0 or data['cell'].max()>=POS_LEN**2:raise ValueError('R137 feature shape')
 for k in FIELDS:
  if not isinstance(data[k],np.ndarray) or not np.isfinite(data[k]).all():raise ValueError('R137 finite array '+k)
 if v.shape!=(n,ACTION_COUNT) or v.dtype!=np.int32 or legal.shape!=v.shape or legal.dtype!=np.bool_ or np.any(v<0) or np.any(v[~legal]) or not np.all(v.sum(1)==BUDGET):raise ValueError('R137 exact own visit accounting')
 c=data['chosen'];q=data['search_q_wl'];wl=data['root_wl'];nr=data['root_nr']
 if c.shape!=(n,) or c.dtype.kind not in 'iu' or np.any(c<0) or np.any(c>=ACTION_COUNT) or np.any(v[np.arange(n),c]<=0) or q.dtype!=np.float32 or q.shape!=v.shape or np.any(q[v==0]) or np.any(abs(q)>1+1e-6) or wl.shape!=(n,) or nr.shape!=(n,) or np.any(abs(wl)>1+1e-6) or np.any(abs(nr)>1e-7):raise ValueError('R137 chosen/Q/root semantics')
def check_td(data,td):
 if td.shape!=(len(data['seat']),3,3) or td.dtype!=np.float32 or not np.isfinite(td).all() or np.any(td<0) or not np.allclose(td.sum(2),1,atol=1e-6,rtol=0):raise ValueError('R137 original TD shape')
@contextmanager
def authorized(receipt_path,expected_sha,data,td):
 raw=Path(receipt_path).read_bytes()
 if not isinstance(expected_sha,str) or sh(raw)!=expected_sha:raise ValueError('R137 external exact receipt SHA required')
 rec=json.loads(raw);structural(data);check_td(data,td)
 if rec.get('schema')!='r137-terminal-replay-receipt-v1' or rec.get('natural_terminal') is not True or rec.get('registration_sha')!=data[MARKER] or rec.get('payload_sha')!=payload_hash(data) or rec.get('td_sha')!=td_hash(td) or rec.get('rows')!=len(data['seat']) or rec.get('terminal_points')!=data['terminal_points'].tolist():raise ValueError('R137 exact verified natural terminal payload')
 schedule=rec.get('learner_schedule')
 if not isinstance(schedule,list) or len(schedule)!=6 or any(len(x)!=8 or any(type(j)!=int or not 0<=j<len(data['seat']) for j in x) for x in schedule):raise ValueError('R137 fixed six-step schedule')
 if CTX.get() is not None:raise ValueError('R137 no nested authority')
 state=dict(receipt_sha=expected_sha,payload_sha=rec['payload_sha'],td_sha=rec['td_sha'],schedule=schedule,cursor=0,initial_model_fp=rec['learner_initial_fp']);token=CTX.set(state)
 try:yield state
 finally:CTX.reset(token)
def assert_bound(data,td,rows):
 x=CTX.get()
 if x is None or payload_hash(data)!=x['payload_sha'] or td_hash(td)!=x['td_sha'] or x['cursor']>=6 or np.asarray(rows).tolist()!=x['schedule'][x['cursor']]:raise ValueError('R137 authorized verified receipt/row/TD/schedule required')
 return x
def before_step(t,data,td,rows,timing_batch):
 from katatank.trajectory import model_fingerprint
 x=assert_bound(data,td,rows)
 if timing_batch is not None or t.registered_course is not None or not t.research_no_lr_warmup or t.batch_size!=8 or t.swa_period!=96 or t.optimizer_name!='SGD' or t.auxiliary or t.trajectory_auxiliary or t.optimistic or t.processed_player_soft or t.processed_joint_opponent or t.state['global_step_samples']!=x['cursor']*8:raise ValueError('R137 exclusive bounded original PVT profile')
 if x['cursor']==0 and (t.optimizer.state or model_fingerprint(t.model)!=x['initial_model_fp']):raise ValueError('R137 fresh optimizer on exact frozen raw model')
def after_step(t):
 x=CTX.get()
 if x is None or t.state['global_step_samples']!=(x['cursor']+1)*8:raise ValueError('R137 actual step state')
 x['cursor']+=1
