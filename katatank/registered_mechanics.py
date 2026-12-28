"""Additional live corruption checks for explicitly registered training.

These checks preserve original optimizer math. They do not authenticate
arbitrarily modified Python code or a caller self-signing a checkpoint.
"""
import hashlib,json
def need(v,msg):
 if not v:raise ValueError('registered mechanics: '+msg)
def group_spec(t):
 names={id(p):k for k,p in t.model.named_parameters()};seen=[];groups=[]
 for g in t.optimizer.param_groups:
  ids=[id(p) for p in g['params']];need(all(x in names for x in ids),'foreign optimizer parameter')
  seen+=ids
  opts={k:v for k,v in g.items() if k!='params'}
  groups.append(dict(parameters=[names[i] for i in ids],options=opts))
 need(len(seen)==len(set(seen))==len(names) and set(seen)==set(names),'parameter group identity/coverage')
 return hashlib.sha256(json.dumps(groups,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def environment_contract(t):
 e=t.env;s=t.state
 need(e["raw_model"] is t.model and e["swa_model"] is t.swa_model and e["optimizer"] is t.optimizer and e["train_state"] is s,"original live environment references")
 expected={"batch_size":t.batch_size,"world_size":1,"swa_period_samples":t.swa_period,"swa_scale":8.0,
  "lookahead_k":6,"lookahead_alpha":.5,"use_muon":False,"use_adamw":False,
  "input_wd_factor":1.,"normal_wd_factor":1.,"normal_attn_wd_factor":1.,
  "noreg_lr_factor":1.,"head_lr_factor":.5,"muon_adam_lr_factor":1.}
 need(all(e[k]==v for k,v in expected.items()),"original registered environment scalars")
 samples=s["global_step_samples"]
 need(type(samples)==int and samples>=0 and samples%t.batch_size==0,"original cursor")
 need(int(t.swa_model.n_averaged)==samples//t.swa_period and s.get("swa_sample_accum")==samples%t.swa_period,"SWA sample relation")
 need(e["lookahead_counter"]==(samples//t.batch_size)%6,"Lookahead sample relation")
 refs=(e["update_and_return_lr_and_wd"],e["get_effective_lr_scale"],e["schedule_update"],t.lookahead,t.swa_update)
 return refs
def live_digest(t):
 import torch
 from katatank.checkpoint import optimizer_digest
 from katatank.trajectory import model_fingerprint
 names={id(p):k for k,p in t.model.named_parameters()};cache=t.env['lookahead_cache']
 need({id(p) for p in cache}==set(names) and len(cache)==len(names),'lookahead parameter identity')
 h=hashlib.sha256(b'registered-optimizer-actual-live-state-v1\0')
 h.update(group_spec(t).encode()+optimizer_digest(t.optimizer.state_dict()).encode()+model_fingerprint(t.model).encode())
 need(t.swa_model is not None,'SWA model missing')
 h.update(model_fingerprint(t.swa_model).encode())
 h.update(json.dumps([t.env['lookahead_counter'],t.state['global_step_samples'],t.state.get('swa_sample_accum'),int(t.swa_model.n_averaged)],allow_nan=False).encode())
 for p,x in sorted(cache.items(),key=lambda kv:names[id(kv[0])]):
  need(x.dtype==p.dtype and x.shape==p.shape and x.device==p.device and bool(torch.isfinite(x).all()),'lookahead tensor shape/type')
  a=x.detach().cpu().contiguous().numpy()
  h.update(names[id(p)].encode()+b'\0'+str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
 return h.hexdigest()
def establish(t):
 t._registered_env_refs=environment_contract(t)
 group=group_spec(t);t.state['tank_registered_groups_sha']=group;t._registered_groups_sha=group
 t._registered_live_digest=live_digest(t)
def assert_live(t):
 need(all(x is y for x,y in zip(environment_contract(t),t._registered_env_refs)),"original registered execution references")
 need(t.state.get('tank_registered_groups_sha')==t._registered_groups_sha==group_spec(t),'optimizer named group / momentum / decay mismatch')
 need(t._registered_live_digest==live_digest(t),'model/optimizer/SWA/Lookahead live state differs')
def update_live(t):
 need(all(x is y for x,y in zip(environment_contract(t),t._registered_env_refs)),"original registered execution references")
 # With fixed source dose below first 250k samples and original LR mode, group
 # scalar values and ordered membership do not change after legitimate steps.
 need(group_spec(t)==t._registered_groups_sha,'unexpected original group change')
 t._registered_live_digest=live_digest(t)
