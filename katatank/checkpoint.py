"""Tank checkpoint boundary using exact upstream save and model state loader.
Only synchronized single-device fixup SGD/Lookahead is supported.
Not compatible with original Go weights or arbitrary production trainers.
"""
import ast
from collections import defaultdict
import logging,os,time,subprocess,textwrap
from pathlib import Path
import math
from katatank.trainer_step import TrainerStep,ROOT,SOURCE,OID
from katatank.nn_model import build_model,verify,tank_model_config
from katatank.nn_features import ACTION_COUNT,SPATIAL,GLOBAL,POS_LEN,FEATURE_SCHEMA
from katatank.trajectory import model_fingerprint
LOAD="python/katago/train/load_model.py"
LOAD_OID="3c086efb77d63122d659cccfeee1331f4a45a03f"
SCHEMA="katatank-checkpoint-v1"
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

def save_checkpoint(trainer,path,config_name,*,allow_v17=False):
    import torch
    from katago.train import modelconfigs
    from katago.train.metrics_pytorch import Metrics
    if trainer.model.config['version']!=15 and not allow_v17:raise ValueError('V17 checkpoint requires explicit experimental opt-in')
    require_sync(trainer)
    if trainer.model.config!=tank_model_config(config_name):
        raise ValueError("checkpoint config mismatch")
    path=Path(path).resolve()
    if not path.parent.is_dir():raise ValueError("checkpoint parent missing")
    state=dict(trainer.state,optimizer_name="SGD",tank_schema=SCHEMA,tank_config_name=config_name,
               tank_io=[SPATIAL,GLOBAL,POS_LEN,ACTION_COUNT],tank_feature_schema=FEATURE_SCHEMA,tank_auxiliary=trainer.auxiliary,tank_trajectory_auxiliary=trainer.trajectory_auxiliary,tank_optimistic=trainer.optimistic,tank_batch_size=trainer.batch_size,
               tank_lr_scale=trainer.lr_scale,tank_source=OID,tank_model_fingerprint=model_fingerprint(trainer.model))
    if trainer.swa_model is not None:
        state.update(tank_swa_period=trainer.swa_period,tank_swa_fingerprint=model_fingerprint(trainer.swa_model))
    if state["global_step_samples"]%(6*trainer.batch_size):raise ValueError("sample count is not synchronized")
    # Original trainer uses temporary file + atomic replace. Dedicated local
    # tank path, no public export, no SWA. Metrics currently have no running
    # auxiliary statistics (only a subset of original losses is connected).
    save_function(trainer.model.config)(trainer.model,trainer.swa_model,trainer.optimizer,Metrics(1,trainer.model),
        trainer.running,state,{},path=str(path),skip_optimizer=False)
    return path

def load_checkpoint(path,device="cpu",expected_config=None,expected_batch=None,*,allow_v17=False):
    import torch
    check_sources()
    from katago.train import load_model
    # No fallback to unsafe unpickling or resetting the optimizer.
    ck=torch.load(path,map_location="cpu",weights_only=True)
    required={"model","optimizer","metrics","running_metrics","train_state","last_val_metrics","config"}
    if not isinstance(ck,dict) or set(ck) not in (required,required|{"swa_model"}):raise ValueError("unexpected checkpoint fields")
    s=ck["train_state"]
    if s.get("tank_schema")!=SCHEMA or s.get("tank_source")!=OID or s.get("optimizer_name")!="SGD" or s.get("tank_io")!=[SPATIAL,GLOBAL,POS_LEN,ACTION_COUNT] or s.get("tank_feature_schema")!=FEATURE_SCHEMA:
        raise ValueError("checkpoint schema/source/IO")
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
    t=TrainerStep(model,batch,lr,swa_period=period,auxiliary=auxiliary,trajectory_auxiliary=trajectory_auxiliary,optimistic=optimistic)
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
    groups=ck["optimizer"]["param_groups"]
    if len(groups)!=len(t.optimizer.param_groups):raise ValueError("optimizer groups")
    for a,b in zip(groups,t.optimizer.param_groups):
        if a["group_name"]!=b["group_name"] or len(a["params"])!=len(b["params"]) or a["momentum"]!=.9:
            raise ValueError("optimizer group mismatch")
    t.optimizer.load_state_dict(ck["optimizer"])
    for p,st in t.optimizer.state.items():
        for k,v in st.items():
            if k!="momentum_buffer" or v.shape!=p.shape or not torch.isfinite(v).all():
                raise ValueError("invalid SGD momentum")
    t.state["global_step_samples"]=samples
    if not t.adaptive:t.running.update(ck["running_metrics"])
    require_sync(t)
    return t
