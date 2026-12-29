"""Tank checkpoint boundary using exact upstream save and model state loader.
Only synchronized single-device Lookahead boundaries are supported.
Not compatible with original Go weights or arbitrary production trainers.
"""
import ast,io
from collections import defaultdict
import hashlib,json,logging,os,time,subprocess,textwrap
from pathlib import Path
import math
from katatank.trainer_step import TrainerStep,ROOT,SOURCE,OID,OPTIMIZERS
from katatank.nn_model import build_model,verify,tank_model_config
from katatank.nn_features import ACTION_COUNT,SPATIAL,GLOBAL,POS_LEN,FEATURE_SCHEMA
from katatank.trajectory import model_fingerprint
LOAD="python/katago/train/load_model.py"
LOAD_OID="3c086efb77d63122d659cccfeee1331f4a45a03f"
SCHEMA="katatank-checkpoint-v2"
def check_sources():
    verify()
    for path,oid in ((SOURCE,OID),(LOAD,LOAD_OID)):
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
            raise RuntimeError("original checkpoint source mismatch: "+path)

def save_function(config):
    import torch
    check_sources()
    src=(ROOT/SOURCE).read_text()
    nodes=[n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=="save"]
    if len(nodes)!=1:raise RuntimeError("upstream save identity")
    n=nodes[0];body=textwrap.dedent("".join(src.splitlines(keepends=True)[n.lineno-1:n.end_lineno]))
    env=dict(torch=torch,logging=logging,time=time,os=os,defaultdict=defaultdict,rank=0,
             gnorm_stats_debug=False,model_config=config)
    exec(compile(body,SOURCE+":"+str(n.lineno),"exec"),env)
    return env["save"]

def require_sync(trainer):
    import torch
    if trainer.env["lookahead_counter"]!=0 or any(not torch.equal(p,trainer.env["lookahead_cache"][p]) for p in trainer.model.parameters()):
        raise ValueError("checkpoint requires synchronized Lookahead boundary")

def optimizer_digest(saved):
    """Local corruption check over ordered parameter groups and lazy optimizer slots."""
    import torch
    h=hashlib.sha256(json.dumps(saved["param_groups"],sort_keys=True,allow_nan=False).encode())
    for idx,slots in sorted(saved["state"].items()):
        for key,x in sorted(slots.items()):
            h.update(f"{idx}:{key}:".encode())
            if isinstance(x,torch.Tensor):
                a=x.detach().cpu().contiguous().numpy()
                h.update(f"{a.shape}:{a.dtype}:".encode()+a.tobytes())
            else:h.update(json.dumps(x,allow_nan=False).encode())
    return h.hexdigest()

def restore_optimizer(t,saved,steps):
    """Validate *before* loading. Upstream Muon may silently drop mismatched state."""
    import torch
    groups=saved["param_groups"];slots=saved["state"]
    layout=t.optimizer.state_dict()["param_groups"]
    if len(groups)!=len(layout) or bool(steps)!=bool(slots):raise ValueError("missing or unexpected optimizer state")
    known=set()
    for g,base,active in zip(groups,layout,t.optimizer.param_groups):
        if {k:v for k,v in g.items() if k not in ("lr","weight_decay")}!={k:v for k,v in base.items() if k not in ("lr","weight_decay")}:
            raise ValueError("optimizer group mismatch")
        if not math.isfinite(g["lr"]) or g["lr"]<=0 or not math.isfinite(g["weight_decay"]) or g["weight_decay"]<0:
            raise ValueError("invalid optimizer schedule")
        momentum=t.optimizer_name=="SGD" or (t.optimizer_name=="Muon" and g["use_muon"])
        keys={"momentum_buffer"} if momentum else {"exp_avg","exp_avg_sq","step"}
        for idx,p in zip(g["params"],active["params"]):
            known.add(idx)
            if idx not in slots:
                if steps and t.optimizer_name=="Muon":raise ValueError("missing Muon state")
                continue # SGD and AdamW skip parameters with no gradients.
            st=slots[idx]
            if set(st)!=keys:raise ValueError("optimizer slot mismatch")
            for k in keys-{"step"}:
                x=st[k]
                if not isinstance(x,torch.Tensor) or x.shape!=p.shape or x.dtype!=p.dtype or not torch.isfinite(x).all():
                    raise ValueError("invalid optimizer tensor")
                if k=="exp_avg_sq" and (x<0).any():raise ValueError("negative second moment")
            if not momentum:
                count=st["step"]
                if t.optimizer_name=="AdamW":
                    if not isinstance(count,torch.Tensor) or count.ndim!=0:raise ValueError("invalid AdamW step")
                    count=count.item()
                elif type(count)!=int or count!=steps:raise ValueError("invalid auxiliary Adam step")
                if not 1<=count<=steps or int(count)!=count:raise ValueError("optimizer step mismatch")
    if not set(slots)<=known:raise ValueError("unknown optimizer parameter")
    t.optimizer.load_state_dict(saved)
    if len(t.optimizer.state)!=len(slots):raise ValueError("optimizer discarded state")

def save_checkpoint(trainer,path,config_name,*,allow_v17=False):
    from katago.train.metrics_pytorch import Metrics
    if trainer.model.config['version']!=15 and not allow_v17:raise ValueError('V17 checkpoint requires explicit experimental opt-in')
    require_sync(trainer)
    if trainer.model.config!=tank_model_config(config_name):
        raise ValueError("checkpoint config mismatch")
    path=Path(path).resolve()
    if not path.parent.is_dir():raise ValueError("checkpoint parent missing")
    if trainer.registered_course is not None:
        from katatank.registered_mechanics import assert_live
        assert_live(trainer)
        from katatank.registered_course import profile
        if trainer.state.get("tank_registered_binding")!=profile(trainer.registered_course,trainer.model,trainer.batch_size,trainer.lr_scale,trainer.swa_period,trainer.optimizer_name,trainer.auxiliary,trainer.trajectory_auxiliary,trainer.optimistic,trainer.processed_player_soft,trainer.env["no_lr_warmup"]) or trainer._registered_step_cursor!=trainer.state["global_step_samples"]:
            raise ValueError("registered checkpoint save binding mismatch")
    state=dict(trainer.state,optimizer_name=trainer.optimizer_name,tank_schema=SCHEMA,tank_config_name=config_name,
               tank_optimizer_digest=optimizer_digest(trainer.optimizer.state_dict()),
               tank_io=[SPATIAL,GLOBAL,POS_LEN,ACTION_COUNT],tank_feature_schema=FEATURE_SCHEMA,tank_auxiliary=trainer.auxiliary,tank_processed_player_soft=trainer.processed_player_soft,tank_processed_joint_opponent=trainer.processed_joint_opponent,tank_trajectory_auxiliary=trainer.trajectory_auxiliary,tank_optimistic=trainer.optimistic,tank_batch_size=trainer.batch_size,
               tank_lr_scale=trainer.lr_scale,tank_source=OID,tank_model_fingerprint=model_fingerprint(trainer.model))
    if trainer.env["no_lr_warmup"]:
        state["tank_no_lr_warmup"]=True
    if trainer.research_no_lr_warmup:
        if not trainer.env["no_lr_warmup"] or trainer.registered_course is not None:raise ValueError("R124 profile mismatch")
        state["tank_research_no_lr_warmup"]=True
    if trainer.swa_model is not None:
        state.update(tank_swa_period=trainer.swa_period,tank_swa_fingerprint=model_fingerprint(trainer.swa_model))
    if state["global_step_samples"]%(6*trainer.batch_size):raise ValueError("sample count is not synchronized")
    # Original save uses a temporary file and atomic replace.
    save_function(trainer.model.config)(trainer.model,trainer.swa_model,trainer.optimizer,Metrics(1,trainer.model),
        trainer.running,state,{},path=str(path),skip_optimizer=False)
    return path

def load_checkpoint(path,device="cpu",expected_config=None,expected_batch=None,*,allow_v17=False,expected_optimizer=None,expected_processed_player_soft=None,expected_no_lr_warmup=None,expected_registered_registry=None,expected_file_sha256=None,expected_processed_joint_opponent=None):
    import torch
    check_sources()
    from katago.train import load_model
    # No fallback to unsafe unpickling or resetting the optimizer.
    if expected_registered_registry is not None and expected_file_sha256 is None:
        raise ValueError("registered checkpoint requires external exact file SHA256")
    if expected_file_sha256 is not None:
        raw=Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected_file_sha256:raise ValueError("checkpoint external file SHA256 mismatch")
        ck=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    else:ck=torch.load(path,map_location="cpu",weights_only=True)
    required={"model","optimizer","metrics","running_metrics","train_state","last_val_metrics","config"}
    if not isinstance(ck,dict) or set(ck) not in (required,required|{"swa_model"}):raise ValueError("unexpected checkpoint fields")
    s=ck["train_state"]
    binding_meta=s.get("tank_registered_binding")
    old_course=s.get("tank_course80_registry_sha")
    if binding_meta is not None or old_course is not None or "tank_registered_groups_sha" in s or expected_registered_registry is not None:
        from katatank.registered_course import binding
        if not isinstance(binding_meta,dict) or expected_registered_registry is None or expected_file_sha256 is None:
            raise ValueError("registered checkpoint requires explicit bound metadata, expected registry and external file SHA256")
        module,_=binding(binding_meta.get("schema"))
        if expected_registered_registry!=module.REGISTRY_SHA or binding_meta.get("registry_sha")!=expected_registered_registry or old_course!=expected_registered_registry:
            raise ValueError("checkpoint expected registered registry mismatch")
        registered_course=binding_meta["schema"]
    else:registered_course=None
    if registered_course=="katatank-r97-r92-processed-player-soft-pvt-v1":
        if expected_processed_player_soft is not True or s.get("tank_processed_player_soft") is not True or binding_meta.get("processed_player_soft") is not True:
            raise ValueError("R97 explicit processed player-soft checkpoint authorization required")
    no_warmup=s.get("tank_no_lr_warmup",False)
    if type(no_warmup)!=bool or (no_warmup and expected_no_lr_warmup is not True) or (expected_no_lr_warmup is not None and (type(expected_no_lr_warmup)!=bool or expected_no_lr_warmup!=no_warmup)):
        raise ValueError("explicit checkpoint no-lr-warmup mode mismatch")
    research_no_warmup=s.get("tank_research_no_lr_warmup",False)
    if type(research_no_warmup)!=bool or (research_no_warmup and (registered_course is not None or not no_warmup)) or (registered_course is None and no_warmup!=research_no_warmup):
        raise ValueError("checkpoint R124 explicit research no-lr-warmup marker mismatch")
    opt=s.get("optimizer_name")
    legacy=s.get("tank_schema")=="katatank-checkpoint-v1" and opt=="SGD" and "tank_optimizer_digest" not in s
    if not (legacy or s.get("tank_schema")==SCHEMA) or s.get("tank_source")!=OID or opt not in OPTIMIZERS or s.get("tank_io")!=[SPATIAL,GLOBAL,POS_LEN,ACTION_COUNT] or s.get("tank_feature_schema")!=FEATURE_SCHEMA:
        raise ValueError("checkpoint schema/source/IO")
    if expected_optimizer is not None and opt!=expected_optimizer:raise ValueError("requested optimizer mismatch")
    if not legacy and optimizer_digest(ck["optimizer"])!=s.get("tank_optimizer_digest"):raise ValueError("optimizer fingerprint mismatch")
    name=s["tank_config_name"];batch=s["tank_batch_size"];lr=s["tank_lr_scale"];samples=s["global_step_samples"]
    if type(batch)!=int or batch<=0 or type(samples)!=int or samples<0 or samples%(6*batch) or not math.isfinite(lr) or lr<=0:
        raise ValueError("checkpoint schedule")
    if expected_config is not None and name!=expected_config or expected_batch is not None and batch!=expected_batch:
        raise ValueError("requested checkpoint config or batch mismatch")
    model=build_model(name)
    if model.config["version"]!=15 and not allow_v17:raise ValueError("V17 checkpoint requires explicit experimental opt-in")
    if model.config!=ck["config"]:raise ValueError("checkpoint model config mismatch")
    model.load_state_dict(load_model.load_model_state_dict(ck),strict=True)
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()) or model_fingerprint(model)!=s["tank_model_fingerprint"]:
        raise ValueError("invalid model state or fingerprint")
    model.to(device)
    period=s.get("tank_swa_period")
    if ("swa_model" in ck)!=(period is not None):raise ValueError("SWA state missing or unexpected")
    auxiliary=s.get("tank_auxiliary",False)
    if type(auxiliary)!=bool:raise ValueError("invalid auxiliary profile")
    trajectory_auxiliary=s.get("tank_trajectory_auxiliary",False)
    if type(trajectory_auxiliary)!=bool:raise ValueError("invalid trajectory auxiliary profile")
    optimistic=s.get("tank_optimistic",False)
    if type(optimistic)!=bool or (optimistic and not auxiliary):raise ValueError("invalid optimistic profile")
    processed_player_soft=s.get("tank_processed_player_soft",False)
    if type(processed_player_soft)!=bool:raise ValueError("invalid processed player-soft profile")
    if expected_processed_player_soft is not None and (type(expected_processed_player_soft)!=bool or processed_player_soft!=expected_processed_player_soft):raise ValueError("requested processed player-soft profile mismatch")
    processed_joint_opponent=s.get("tank_processed_joint_opponent",False)
    if type(processed_joint_opponent)!=bool or (expected_processed_joint_opponent is not None and (type(expected_processed_joint_opponent)!=bool or expected_processed_joint_opponent!=processed_joint_opponent)):
        raise ValueError("requested processed joint opponent profile mismatch")
    t=TrainerStep(model,batch,lr,swa_period=period,auxiliary=auxiliary,trajectory_auxiliary=trajectory_auxiliary,optimistic=optimistic,optimizer_name=opt,processed_player_soft=processed_player_soft,registered_course=registered_course,registered_no_lr_warmup=no_warmup if registered_course is not None else False,processed_joint_opponent=processed_joint_opponent,research_no_lr_warmup=research_no_warmup)
    if registered_course is not None and t.state["tank_registered_binding"]!=binding_meta:raise ValueError("checkpoint registered optimizer/profile mismatch")
    if t.adaptive:
        for k in ("modelnorm_normal_baseline","modelnorm_input_baseline"):
            if k not in s or not math.isfinite(s[k]) or s[k]<=0:raise ValueError("invalid adaptive norm baseline")
            t.state[k]=s[k]
        running=ck["running_metrics"]
        if set(running)!={"sums","weights"} or set(running["sums"])!=set(running["weights"]):raise ValueError("adaptive running metrics")
        if samples>0 and not {"norm_normal_batch","norm_input_batch"}<=set(running["sums"]):raise ValueError("missing adaptive norm history")
        for k,v in running["sums"].items():
            w=running["weights"][k]
            if not math.isfinite(v) or v<0 or not math.isfinite(w) or w<=0:raise ValueError("invalid adaptive norm history")
        t.running["sums"].update(running["sums"]);t.running["weights"].update(running["weights"])
    if t.swa_model is not None:
        accum=s.get("swa_sample_accum")
        if not isinstance(accum,(float,int)) or not math.isfinite(accum) or not 0<=accum<period or accum>samples:raise ValueError("invalid SWA sample counter")
        t.state["swa_sample_accum"]=accum
        t.swa_model.load_state_dict(ck["swa_model"],strict=True)
        if int(t.swa_model.n_averaged)<0 or int(t.swa_model.n_averaged)>samples//batch or any(not torch.isfinite(v).all() for v in t.swa_model.state_dict().values()) or model_fingerprint(t.swa_model)!=s.get("tank_swa_fingerprint"):raise ValueError("invalid SWA state")
    elif "swa_sample_accum" in s or "tank_swa_fingerprint" in s:raise ValueError("unexpected SWA metadata")
    restore_optimizer(t,ck["optimizer"],samples//batch)
    for key in ("tank_train_maps","tank_gate_maps","tank_opponent_train_maps"):
        if key in s:
            ids=s[key]
            if type(ids)!=list or any(type(i)!=str or not i for i in ids) or ids!=sorted(set(ids)):
                raise ValueError("invalid map history")
            t.state[key]=ids
    if "tank_fire_profile" in s:
        if s["tank_fire_profile"] not in ("unrestricted","instant-contact-2p-v1","forward-contact-2p-v2","locked-flight-2p-v3"):raise ValueError("invalid action profile")
        t.state["tank_fire_profile"]=s["tank_fire_profile"]
    if s.get("tank_unknown_history") or (legacy and samples):t.state["tank_unknown_history"]=True
    if registered_course is not None:
        if batch!=8 or not 0<=samples<=16320:raise ValueError("checkpoint registered dose mismatch")
    t.state["global_step_samples"]=samples
    if registered_course is not None:t._registered_step_cursor=samples
    if not t.adaptive:t.running.update(ck["running_metrics"])
    t.env["no_lr_warmup"]=no_warmup
    if no_warmup:
        before=optimizer_digest(t.optimizer.state_dict())
        t.env["update_and_return_lr_and_wd"]("never")
        if optimizer_digest(t.optimizer.state_dict())!=before:raise ValueError("resumed no-lr-warmup schedule differs")
    require_sync(t)
    if registered_course is not None:
        from katatank.registered_mechanics import group_spec,establish
        if s.get("tank_registered_groups_sha")!=t._registered_groups_sha or group_spec(t)!=t._registered_groups_sha:
            raise ValueError("checkpoint registered optimizer groups mismatch")
        establish(t)
    return t
