"""Bounded single-device steps using the upstream optimizers, Lookahead and SWA."""
import ast
import logging
import math
import subprocess
import textwrap
from typing import Dict,List
from collections import defaultdict
from katatank.nn_model import ROOT,verify,forward,TRANSFORMER_CONFIGS,Q_CONFIGS,tank_model_config
from katatank.nn_features import ACTION_COUNT
SOURCE="python/train.py"
OID="a425910d96c0c7f66940e212b7c976bb1babf7d3"
HELPER="python/katago/train/trainloop_helpers.py"
HELPER_OID="b19e74def8167f3ed1b4c8ff13564408db690420"
OPTIMIZERS=("SGD","AdamW","Muon")
MUON_OID="25527ec4e39369f0accaa6fadbbbb3cf8623ad84"
def upstream_functions(env):
    for path,oid in ((SOURCE,OID),(HELPER,HELPER_OID),("python/katago/train/metrics_logging.py","d2f9d600f0916f9bcb684a3e85f2a25012f7d82f")):
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
            raise RuntimeError("upstream training source mismatch")
    src=(ROOT/SOURCE).read_text();tree=ast.parse(src);lines=src.splitlines(keepends=True)
    for name in ("get_is_muon_suitable","get_weight_decay","get_param_groups","update_and_return_lr_and_wd"):
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name]
        if len(nodes)!=1:raise RuntimeError("upstream function identity")
        n=nodes[0]
        body=textwrap.dedent("".join(lines[n.lineno-1:n.end_lineno]))
        exec(compile(body,SOURCE+":"+str(n.lineno),"exec"),env)
    if env["use_muon"]:
        for path,oid in (("python/muon/muon.py",MUON_OID),("python/katago/train/perf_config.py","c65b2baddf320273270c068ba6e4f22c427d15b6")):
            if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()!=oid:
                raise RuntimeError("upstream Muon source mismatch")
        from muon.muon import SingleDeviceMuonWithAuxAdam
        env.update(SingleDeviceMuonWithAuxAdam=SingleDeviceMuonWithAuxAdam,
            use_normuon=False,use_aurora=False,aurora_pp_iterations=2,aurora_pp_beta=.5,
            ns_steps=5,use_polar_express=False)
    # Use the complete constructor branch. world_size=1 selects the official
    # single-device class, including its parameter ordering and auxiliary Adam.
    init=textwrap.dedent("".join(lines[959:968]))
    if not init.startswith("if use_adamw:") or not init.rstrip().endswith("momentum=0.9)"):
        raise RuntimeError("upstream optimizer boundary")
    exec(compile(init,SOURCE+":960","exec"),env)
    # Treat this bounded stream as a single epoch, including across resumes.
    update=textwrap.dedent("".join(lines[1894:1898]))
    if not update.startswith('if train_state["global_step_samples"]') or not update.rstrip().endswith('log_if="never")'):
        raise RuntimeError("upstream schedule boundary")
    env["schedule_update"]=compile(update,SOURCE+":1895","exec")
    # Exact lookahead block, using its own existing state variables.
    body=textwrap.dedent("".join(lines[1904:1918]))
    if not body.startswith("in_between_lookaheads = False") or not body.rstrip().endswith("in_between_lookaheads = True"):
        raise RuntimeError("lookahead boundary")
    return compile(body,SOURCE+":1905","exec")

def loss_parts(model,data,td,rows,*,auxiliary=False,trajectory_auxiliary=False,optimistic=False,processed_player_soft=False,processed_joint_opponent=False,verified_batch=None):
    import torch
    from katago.train.metrics_pytorch import Metrics
    source=(data["schema"],data["source"])
    from katatank.policy_target_schema import SCHEMA as V2,OFF_POLICY_SCHEMA,OFF_RAW_SCHEMA,OFF_SOURCE,INTEGRATED_SCHEMA,CONDITIONAL_SCHEMA,CONDITIONAL_SOURCE,REFLECTED_SCHEMA,REFLECTED_SOURCE,COURSE80_SCHEMA,COURSE80_SOURCE,COURSE87_SCHEMA,COURSE87_SOURCE,COURSE92_SCHEMA,COURSE92_SOURCE,COURSE97_SCHEMA,COURSE97_SOURCE,validate_targets
    from katatank.r137_conditioned_scope import SCHEMA as R137_SCHEMA,SOURCE as R137_SOURCE,MARKER as R137_MARKER,assert_bound as r137_bound
    if R137_MARKER in data and source!=(R137_SCHEMA,R137_SOURCE):raise ValueError("R137 source relabeling")
    if source==(R137_SCHEMA,R137_SOURCE):
        if auxiliary or trajectory_auxiliary or optimistic or processed_player_soft or processed_joint_opponent:raise ValueError("R137 exclusive own PVT")
        r137_bound(data,td,rows)
    processed=source in ((R137_SCHEMA,R137_SOURCE),(V2,"simultaneous_marginal_search"),(OFF_POLICY_SCHEMA,OFF_SOURCE),(INTEGRATED_SCHEMA,"simultaneous_marginal_search"),(CONDITIONAL_SCHEMA,CONDITIONAL_SOURCE),(REFLECTED_SCHEMA,REFLECTED_SOURCE),(COURSE80_SCHEMA,COURSE80_SOURCE),(COURSE87_SCHEMA,COURSE87_SOURCE),(COURSE92_SCHEMA,COURSE92_SOURCE),(COURSE97_SCHEMA,COURSE97_SOURCE))
    # Soft-head evidence is scoped to the previous verified v2 profile; the
    # unified root collector may use it only after a separately tracked test.
    if type(processed_player_soft)!=bool or (processed_player_soft and (source[0] in (INTEGRATED_SCHEMA,CONDITIONAL_SCHEMA,REFLECTED_SCHEMA,COURSE80_SCHEMA,COURSE87_SCHEMA,COURSE92_SCHEMA) or not processed or auxiliary or trajectory_auxiliary or optimistic)):
        raise ValueError("processed player-soft requires exclusive verified v2 profile")
    if type(processed_joint_opponent)!=bool or (processed_joint_opponent and (source!=(V2,"simultaneous_marginal_search") or not processed_player_soft)):
        raise ValueError("explicit intact V2 joint opponent requires player soft")
    if source[0]==COURSE97_SCHEMA and processed_player_soft is not True:
        raise ValueError("R97 requires explicit processed player-soft objective")
    from katatank.registered_course import source_metadata as course_payload,binding
    if course_payload(data) and source not in ((COURSE80_SCHEMA,COURSE80_SOURCE),(COURSE87_SCHEMA,COURSE87_SOURCE),(COURSE92_SCHEMA,COURSE92_SOURCE),(COURSE97_SCHEMA,COURSE97_SOURCE)):raise ValueError("course80 source relabeling")
    if verified_batch is not None:
        from katatank.duel_verified_batch import require_loss_ticket
        require_loss_ticket(verified_batch,model,data,td,rows,unsupported=not processed or auxiliary or trajectory_auxiliary or optimistic or processed_player_soft or processed_joint_opponent)
    if processed:
        if verified_batch is None:validate_targets(data)
        if auxiliary or trajectory_auxiliary or optimistic:raise ValueError("v2 auxiliary/optimistic targets not yet adapted")
    if source in ((COURSE80_SCHEMA,COURSE80_SOURCE),(COURSE87_SCHEMA,COURSE87_SOURCE),(COURSE92_SCHEMA,COURSE92_SOURCE),(COURSE97_SCHEMA,COURSE97_SOURCE)):
        module,_=binding(source[0])
        module.validate_bound_rows(data,td,rows)
    if not processed and source not in ((OFF_RAW_SCHEMA,OFF_SOURCE),("katatank-search-visits-v1","simultaneous_marginal_search"),("katatank-shuffled-rows-v1","verified_search_window"),("katatank-sparring-reanalysis-v1","replayed_native_opponent_hero_search"),("katatank-curriculum-v1","verified_mixed_reanalysis")):
        raise ValueError("search data required")
    device=next(model.parameters()).device
    sp,g,l,i,p=[torch.from_numpy(data[k][rows]).to(device) for k in ("spatial","global_input","legal","cell","prep")]
    visits=torch.from_numpy(data["search_visits"][rows]).to(device)
    if (visits<0).any() or (visits[~l]!=0).any() or (visits.sum(1)<=0).any():raise ValueError("invalid visits")
    policy,value,raw=forward(model,sp,g,l,i,p)
    target=visits.float()/visits.sum(1,keepdim=True)
    if processed:
        target=torch.from_numpy(data["target_normalized"][rows]).to(device=device,dtype=target.dtype)
    points=data["row_terminal_points"][rows] if source[0] in ("katatank-shuffled-rows-v1","katatank-sparring-reanalysis-v1","katatank-curriculum-v1") else data["terminal_points"][data["seat"][rows]]
    pts=torch.from_numpy(points/100).to(device)
    v=torch.stack((pts,1-pts,torch.zeros_like(pts)),1)
    t=torch.as_tensor(td[rows],dtype=value.dtype,device=device)
    if not torch.isfinite(v).all() or (v<0).any() or not torch.isfinite(t).all() or (t<0).any() or not torch.allclose(t.sum(2),torch.ones_like(t[:,:,0]),atol=1e-6,rtol=0):raise ValueError("invalid value targets")
    m=Metrics(1,model);m.policy_len=ACTION_COUNT
    w=torch.ones(len(rows),device=device)
    from katatank.loss_policy import tank_loss
    policy_loss=tank_loss(m,"loss_policy_player_samplewise",policy[:,0].masked_fill(~l,-5000.),target,w,w).sum()
    value_loss=tank_loss(m,"loss_value_samplewise",value,v,w,w).sum()
    td_loss=tank_loss(m,"loss_td_value_samplewise",model.postprocess_output(raw)[0][2],t,w,w).sum()
    parts=(policy_loss,value_loss,td_loss)
    # Original version-15 policy coefficient and train.py default value/TD coefficients.
    if model.config.get("predict_q_values"):
        from katatank.q_targets import winloss_loss
        q=torch.from_numpy(data["search_q_wl"][rows]).to(device)
        q_loss=winloss_loss(m,policy,q,visits,l,w).sum()
        parts+=(q_loss,)
    if processed_player_soft:
        from katatank.processed_player_soft import loss as soft_loss
        parts+=(8.*soft_loss(m,policy,l,torch.from_numpy(data["target_int16"][rows]).to(device),w),)
    if processed_joint_opponent:
        from katatank.processed_joint_opponent import loss as opponent_loss
        parts+=opponent_loss(m,model,raw,i,p,data,rows,w)
    if auxiliary:
        from katatank.auxiliary_targets import auxiliary_losses
        soft,error=auxiliary_losses(m,policy,l,visits,model.postprocess_output(raw)[0],t,w)
        parts+=(8.*soft,error) # original train.py default soft policy coefficient
    if trajectory_auxiliary:
        from katatank.trajectory_targets import trajectory_losses
        parts+=trajectory_losses(m,model,raw,sp,i,p,data,rows,w)
    if optimistic:
        if not auxiliary:raise ValueError("optimistic requires error-head auxiliary training")
        from katatank.optimistic_targets import optimistic_losses
        parts+=optimistic_losses(m,policy,l,target,v,t,model.postprocess_output(raw)[0],w)
    return parts

class TrainerStep:
    def __init__(self,model,batch_size,lr_scale=1.0,*,swa_period=None,auxiliary=False,trajectory_auxiliary=False,optimistic=False,optimizer_name="SGD",processed_player_soft=False,registered_course=None,registered_no_lr_warmup=False,processed_joint_opponent=False,research_no_lr_warmup=False):
        import torch
        verify()
        from katago.train.metrics_pytorch import Metrics
        if optimizer_name not in OPTIMIZERS:raise ValueError("unsupported optimizer")
        self.optimizer_name=optimizer_name
        v15=model.config["version"]==15 and model.get_norm_kind()=="fixup"
        v17=any(model.config==tank_model_config(name) for name in TRANSFORMER_CONFIGS+Q_CONFIGS)
        if not (v15 or v17) or batch_size<1 or not math.isfinite(lr_scale) or lr_scale<=0:
            raise ValueError("only V15 fixup or explicit V17 fson branches")
        from katatank.nn_features import SPATIAL,GLOBAL,POS_LEN
        if model.bin_input_shape!=[SPATIAL,POS_LEN,POS_LEN] or model.global_input_shape!=[GLOBAL] or model.policy_head.conv2p.out_channels!=model.policy_head.num_policy_outputs*ACTION_COUNT:
            raise ValueError("tank projection boundary required")
        if type(auxiliary)!=bool:raise ValueError("auxiliary profile must be boolean")
        if type(trajectory_auxiliary)!=bool:raise ValueError("trajectory auxiliary profile must be boolean")
        if type(optimistic)!=bool or (optimistic and not auxiliary):raise ValueError("optimistic requires error-head auxiliary training")
        if type(processed_player_soft)!=bool or (processed_player_soft and (auxiliary or trajectory_auxiliary or optimistic)):raise ValueError("exclusive processed player-soft profile")
        if type(processed_joint_opponent)!=bool or (processed_joint_opponent and (not processed_player_soft or registered_course is not None)):
            raise ValueError("explicit nonregistered joint opponent profile")
        self.processed_joint_opponent=processed_joint_opponent
        self.processed_player_soft=processed_player_soft
        self.optimistic=optimistic
        self.trajectory_auxiliary=trajectory_auxiliary
        self.auxiliary=auxiliary
        self.adaptive=v17
        self.model=model;self.batch_size=batch_size
        self.state={"global_step_samples":0};self.running={}
        if type(registered_no_lr_warmup)!=bool or (registered_course is None and registered_no_lr_warmup):raise ValueError("explicit registered warmup mode")
        if type(research_no_lr_warmup)!=bool or (research_no_lr_warmup and (registered_course is not None or registered_no_lr_warmup or not v15 or optimizer_name!="SGD" or auxiliary or trajectory_auxiliary or optimistic or processed_player_soft or processed_joint_opponent or lr_scale!=1.0 or batch_size!=8 or swa_period!=96)):
            raise ValueError("R124 explicit PVT-only research no-lr-warmup profile")
        self.research_no_lr_warmup=research_no_lr_warmup
        self.registered_course=registered_course
        self._registered_step_cursor=0
        if registered_course is not None:
            from katatank.registered_course import profile
            contract=profile(registered_course,model,batch_size,lr_scale,swa_period,optimizer_name,auxiliary,trajectory_auxiliary,optimistic,processed_player_soft,registered_no_lr_warmup)
            self.state["tank_registered_binding"]=contract
            self.state["tank_course80_registry_sha"]=contract["registry_sha"] # backward diagnostic marker, not sole trust

        if self.adaptive:
            norms=Metrics.get_model_norms(model)
            self.state["modelnorm_normal_baseline"]=norms["normal"]
            self.state["modelnorm_input_baseline"]=norms["input"]
            if min(norms["normal"],norms["input"])<=0:raise ValueError("invalid initial model norms")
            self.running={"sums":defaultdict(float),"weights":defaultdict(float)}
        self.env=dict(torch=torch,math=math,logging=logging,Dict=Dict,List=List,raw_model=model,train_state=self.state,running_metrics=self.running,
            use_adamw=optimizer_name=="AdamW",use_muon=optimizer_name=="Muon",muon_adam_lr_factor=1.,
            world_size=1,batch_size=batch_size,input_wd_factor=1.,normal_wd_factor=1.,
            normal_attn_wd_factor=1.,get_effective_lr_scale=lambda state:lr_scale,no_lr_warmup=registered_no_lr_warmup or research_no_lr_warmup,
            noreg_lr_factor=1.,head_lr_factor=.5,lookahead_alpha=.5,lookahead_k=6,lookahead_counter=0)
        self.lookahead=upstream_functions(self.env)
        self.optimizer=self.env["optimizer"]
        groups=self.optimizer.param_groups
        flat=[id(p) for g in groups for p in g["params"]]
        if len(flat)!=len(set(flat)) or set(flat)!={id(p) for p in model.parameters()}:raise RuntimeError("invalid upstream parameter grouping")
        self.env["update_and_return_lr_and_wd"]("never")
        self.env["lookahead_cache"]={p:p.detach().clone() for p in model.parameters()}
        self.lr_scale=lr_scale
        self.swa_model=None;self.swa_period=swa_period
        if swa_period is not None:self._enable_swa(swa_period)
        if self.registered_course is not None:
            from katatank.registered_mechanics import establish
            establish(self)
    def _enable_swa(self,period):
        from torch.optim.swa_utils import AveragedModel
        if type(period)!=int or period<1:raise ValueError("SWA period")
        lines=(ROOT/SOURCE).read_text().splitlines(keepends=True)
        init=textwrap.dedent("".join(lines[938:941]))
        update=textwrap.dedent("".join(lines[1919:1926]))
        if not init.startswith("new_factor = 1.0 / swa_scale") or not update.startswith("if swa_model is not None and swa_scale is not None:") or not update.rstrip().endswith("swa_model.update_parameters(raw_model)"):
            raise RuntimeError("upstream SWA boundary")
        self.state["swa_sample_accum"]=0.0
        self.env.update(AveragedModel=AveragedModel,swa_scale=8.,swa_period_samples=period)
        exec(compile(init,SOURCE+":939","exec"),self.env)
        self.swa_model=self.env["swa_model"]
        self.swa_update=compile(update,SOURCE+":1920","exec")
    def set_registered_no_lr_warmup(self,enabled):
        from katatank.registered_course import profile
        if self.registered_course is None or type(enabled)!=bool or self.state["global_step_samples"]!=0 or len(self.optimizer.state):
            raise ValueError("registered warmup requires explicit fresh zero-step optimizer")
        from katatank.registered_mechanics import assert_live,establish
        assert_live(self)
        self.state["tank_registered_binding"]=profile(self.registered_course,self.model,self.batch_size,self.lr_scale,self.swa_period,self.optimizer_name,self.auxiliary,self.trajectory_auxiliary,self.optimistic,self.processed_player_soft,enabled)
        self.env["no_lr_warmup"]=enabled
        self.env["update_and_return_lr_and_wd"]("never")
        establish(self)
    def step(self,data,td,rows,*,timing_batch=None,verified_context=None):
        import torch
        from katago.train.trainloop_helpers import clip_gradients_and_record
        if len(rows)!=self.batch_size:raise ValueError("fixed batch size")
        from katatank.r137_conditioned_scope import SCHEMA as R137_SCHEMA,SOURCE as R137_SOURCE,MARKER as R137_MARKER,before_step as r137_before,after_step as r137_after
        is_r137=(data.get("schema"),data.get("source"))==(R137_SCHEMA,R137_SOURCE)
        if R137_MARKER in data and not is_r137:raise ValueError("R137 source relabeling")
        if is_r137:r137_before(self,data,td,rows,timing_batch)
        from katatank.registered_course import binding,profile,source_metadata,exact_source
        course_schema="katatank-r80-conditional-course16-pvt-v1"
        course=data.get("schema") in (course_schema,"katatank-r87-verified-egocentric-course16-pvt-v1","katatank-r92-two-source-conditional-course16-pvt-v1","katatank-r97-r92-processed-player-soft-pvt-v1") or source_metadata(data)
        recorded=self.state.get("tank_registered_binding")
        if course and self.registered_course is None:
            raise ValueError("registered course requires explicit zero-sample or bound restored optimizer")
        if self.registered_course is not None:
            if timing_batch is not None:raise ValueError("registered course cannot consume uncommitted timing_batch")
            if self._registered_step_cursor!=self.state["global_step_samples"]:raise ValueError("registered optimizer cursor not authenticated by zero-step or checkpoint restore")
            if self._registered_step_cursor==0:
                from katatank.trajectory import model_fingerprint
                if not isinstance(recorded,dict) or model_fingerprint(self.model)!=recorded["initial_fingerprint"] or len(self.optimizer.state) or self.swa_model is None or int(self.swa_model.n_averaged)!=0:
                    raise ValueError("registered course requires verified fresh initialization")
            if recorded!=profile(self.registered_course,self.model,self.batch_size,self.lr_scale,self.swa_period,self.optimizer_name,self.auxiliary,self.trajectory_auxiliary,self.optimistic,self.processed_player_soft,self.env["no_lr_warmup"]):
                raise ValueError("registered course optimizer/profile lock")
            if not exact_source(data,self.registered_course):raise ValueError("registered course optimizer source lock")
            if self.state.get("tank_course80_registry_sha")!=recorded["registry_sha"]:raise ValueError("registered course registry lock")
            m,_=binding(self.registered_course)
            if not isinstance(self.optimizer,torch.optim.SGD) or self.optimizer is not self.env["optimizer"] or self.env["use_muon"] or self.env["use_adamw"] or self.env["lookahead_k"]!=6 or self.env["lookahead_alpha"]!=.5:
                raise ValueError("registered course optimizer mechanism")
            expected=6e-5 if recorded["no_lr_warmup"] else 3e-6
            if len(self.optimizer.param_groups)!=6 or any(abs(g["lr"]-lr)>1e-15 for g,lr in zip(self.optimizer.param_groups,[expected]*4+[expected*.5]*2)):
                raise ValueError("registered course optimizer learning-rate lock")
            from katatank.registered_mechanics import assert_live
            assert_live(self)
            m.validate_schedule(data,rows,self.state["global_step_samples"],self.batch_size)
        elif recorded is not None or self.state.get("tank_course80_registry_sha") is not None:
            raise ValueError("registered course missing explicit optimizer authorization")
        ticket=None
        if verified_context is not None:
            from katatank.duel_verified_batch import VerifiedBatchContext
            if type(verified_context) is not VerifiedBatchContext:raise ValueError("R142 invalid context")
            ticket=verified_context.begin(self,data,td,rows,timing_batch)
        self.model.train();self.optimizer.zero_grad(set_to_none=True)
        parts=loss_parts(self.model,data,td,rows,auxiliary=self.auxiliary,trajectory_auxiliary=self.trajectory_auxiliary,optimistic=self.optimistic,processed_player_soft=self.processed_player_soft,processed_joint_opponent=self.processed_joint_opponent,verified_batch=ticket)
        if self.adaptive:
            from katago.train.metrics_pytorch import Metrics
            from katago.train.metrics_logging import accumulate_metrics
            norm_metrics=Metrics.get_model_norm_metrics(self.model)
        loss=.930*parts[0]+.6*parts[1]+.6*parts[2]+sum(parts[3:])
        if timing_batch is not None:
            from katatank.duel_timing import timing_logits
            timing_score,labels=timing_logits(self.model,timing_batch)
            if len(labels)!=self.batch_size or not ((labels==0)|(labels==1)).all():raise ValueError("unverified timing target")
            loss=loss+torch.nn.functional.binary_cross_entropy_with_logits(timing_score,labels,reduction="sum")
        if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):raise RuntimeError("nonfinite gradient")
        # train.py 1777-1803, default clip scale and supported norm kinds.
        cap=(2500. if self.optimizer_name=="SGD" else 11000.)*math.sqrt(self.batch_size/256.)/math.sqrt(max(1e-7,self.lr_scale))
        metrics={}
        clip_gradients_and_record(self.model,cap,metrics,self.batch_size)
        if self.research_no_lr_warmup:
            research_pre_lr=[float(g["lr"]) for g in self.optimizer.param_groups]
            research_pre_wd=[float(g["weight_decay"]) for g in self.optimizer.param_groups]
            research_gnorm=float(metrics["gnorm_batch"])
            if not math.isfinite(research_gnorm):raise ValueError("nonfinite clip norm")
        self.optimizer.step()
        self.state["global_step_samples"]+=self.batch_size
        if self.registered_course is not None:self._registered_step_cursor=self.state["global_step_samples"]
        if self.adaptive:
            # Original no-lookahead-print accumulation branch. Norms are
            # pre-update as in the original training metrics call. No epoch
            # logging/reset in this bounded research step.
            accumulate_metrics(self.running["sums"],self.running["weights"],norm_metrics,self.batch_size,decay=.995,new_weight=1.)
        self.env["batch_count_this_epoch"]=self.state["global_step_samples"]//self.batch_size
        exec(self.env["schedule_update"],self.env)
        exec(self.lookahead,self.env)
        if self.swa_model is not None:exec(self.swa_update,self.env)
        if self.registered_course is not None:
            from katatank.registered_mechanics import update_live
            update_live(self)
        if is_r137:r137_after(self)
        result={"loss_sum":float(loss.detach()),"samples":self.state["global_step_samples"],"lookahead_counter":self.env["lookahead_counter"]}
        if is_r137 or self.registered_course is not None or data.get("schema") in ("katatank-search-policy-target-v2","katatank-r75-conditional-pvt-v1","katatank-r78-stored-policy-reflection-v1","katatank-r80-conditional-course16-pvt-v1"):
            result.update(policy_loss_sum=float(parts[0].detach()),value_loss_sum=float(parts[1].detach()),td_loss_sum=float(parts[2].detach()))
        if self.registered_course=="katatank-r97-r92-processed-player-soft-pvt-v1":
            if len(parts)!=4:raise RuntimeError("R97 exact four objective parts")
            result.update(player_soft_weighted_loss_sum=float(parts[3].detach()),player_soft_loss_sum=float(parts[3].detach()/8.))
        if self.processed_joint_opponent:
            if len(parts)!=6:raise ValueError("R115 six objective terms")
            result.update(policy_loss_sum=float(parts[0].detach()),value_loss_sum=float(parts[1].detach()),td_loss_sum=float(parts[2].detach()),player_soft_weighted_loss_sum=float(parts[3].detach()),opponent_loss_sum=float(parts[4].detach()),opponent_soft_weighted_loss_sum=float(parts[5].detach()))
        if self.research_no_lr_warmup:
            result.update(research_lr=research_pre_lr,research_wd=research_pre_wd,research_clip_cap=cap,research_preclip_norm=research_gnorm)
        if ticket is not None:verified_context.finish(ticket,self)
        return result
