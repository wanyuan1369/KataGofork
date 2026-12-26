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
from katatank.nn_model import build_model,verify
from katatank.nn_features import ACTION_COUNT,SPATIAL,GLOBAL,POS_LEN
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

def save_checkpoint(trainer,path,config_name):
    import torch
    from katago.train import modelconfigs
    from katago.train.metrics_pytorch import Metrics
    if trainer.model.config['version']!=15:raise ValueError('V17 checkpoint state not yet verified')
    require_sync(trainer)
    if trainer.model.config!=modelconfigs.get_config(config_name):
        raise ValueError("checkpoint config mismatch")
    path=Path(path).resolve()
    if not path.parent.is_dir():raise ValueError("checkpoint parent missing")
    state=dict(trainer.state,optimizer_name="SGD",tank_schema=SCHEMA,tank_config_name=config_name,
               tank_io=[SPATIAL,GLOBAL,POS_LEN,ACTION_COUNT],tank_batch_size=trainer.batch_size,
               tank_lr_scale=trainer.lr_scale,tank_source=OID,tank_model_fingerprint=model_fingerprint(trainer.model))
    if state["global_step_samples"]%(6*trainer.batch_size):raise ValueError("sample count is not synchronized")
    # Original trainer uses temporary file + atomic replace. Dedicated local
    # tank path, no public export, no SWA. Metrics currently have no running
    # auxiliary statistics (only a subset of original losses is connected).
    save_function(trainer.model.config)(trainer.model,None,trainer.optimizer,Metrics(1,trainer.model),
        trainer.running,state,{},path=str(path),skip_optimizer=False)
    return path

def load_checkpoint(path,device="cpu",expected_config=None,expected_batch=None):
    import torch
    check_sources()
    from katago.train import load_model
    # No fallback to unsafe unpickling or resetting the optimizer.
    ck=torch.load(path,map_location="cpu",weights_only=True)
    required={"model","optimizer","metrics","running_metrics","train_state","last_val_metrics","config"}
    if not isinstance(ck,dict) or set(ck)!=required:raise ValueError("unexpected checkpoint fields")
    s=ck["train_state"]
    if s.get("tank_schema")!=SCHEMA or s.get("tank_source")!=OID or s.get("optimizer_name")!="SGD" or s.get("tank_io")!=[SPATIAL,GLOBAL,POS_LEN,ACTION_COUNT]:
        raise ValueError("checkpoint schema/source/IO")
    name=s["tank_config_name"];batch=s["tank_batch_size"];lr=s["tank_lr_scale"];samples=s["global_step_samples"]
    if type(batch)!=int or batch<=0 or type(samples)!=int or samples<0 or samples%(6*batch) or not math.isfinite(lr) or lr<=0:
        raise ValueError("checkpoint schedule")
    if expected_config is not None and name!=expected_config or expected_batch is not None and batch!=expected_batch:
        raise ValueError("requested checkpoint config or batch mismatch")
    model=build_model(name)
    if model.config["version"]!=15:raise ValueError("V17 checkpoint state not yet verified")
    if model.config!=ck["config"]:raise ValueError("checkpoint model config mismatch")
    model.load_state_dict(load_model.load_model_state_dict(ck),strict=True)
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()) or model_fingerprint(model)!=s["tank_model_fingerprint"]:
        raise ValueError("invalid model state or fingerprint")
    model.to(device)
    t=TrainerStep(model,batch,lr)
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
    t.running.update(ck["running_metrics"])
    require_sync(t)
    return t
