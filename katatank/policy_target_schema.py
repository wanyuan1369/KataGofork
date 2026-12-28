"""Opt-in independent seat policy-target projection, not a joint distribution.
Original explore/inverse use compiled pinned KataGo functions. Python orchestration
maps searchresults.cpp:82-195,299-327,432-442 and play.cpp:917-953.
Only deterministic already sampled root edges, opt-in win/loss LCB; no noise/human/pass/Go.
"""
import math,subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
SCHEMA="katatank-search-policy-target-v2"
RAW_SCHEMA="katatank-search-visits-v1"
OFF_POLICY_SCHEMA="katatank-reanalysis-policy-target-v2"
INTEGRATED_SCHEMA="katatank-integrated-selfplay-v1"
CONDITIONAL_SCHEMA="katatank-r75-conditional-pvt-v1"
CONDITIONAL_SOURCE="conditional_responsive_marginal_search"
# Exact independently replayed full-source receipt used by the actual loader.
# The learner checks the separate registered corpus manifest as well.
CONDITIONAL_CORPUS_SHA="c94150e7e6e03116f6181c78c2243cb3497ce321a4cda0993758c0fcb83bf806"
CONDITIONAL_CATALOG_SHA="22980f4d6dd3ec25556b95f920f87a4ae48677b21ee37e265a288662bd37491d"
REFLECTED_SCHEMA="katatank-r78-stored-policy-reflection-v1"
REFLECTED_SOURCE="conditional_responsive_marginal_search_stored_reflection"
REFLECTED_RECEIPT_SHA="3e996aea22ac32b8d1d4f167a45a8a382f8b8c829dda1b92c05bc4b80f3bbf76"
OFF_RAW_SCHEMA="katatank-reanalysis-raw-v1"
OFF_SOURCE="own_teacher_native_reanalysis"
PROFILE="independent-seat-no-lcb-v1"
LCB_PROFILE="independent-seat-unit-wl-lcb-v1"
LCB_EXTRA={"target_weight_sq","target_utility_sq"}
def extra_fields(profile):
    if profile==PROFILE:return EXTRA
    if profile==LCB_PROFILE:return EXTRA|LCB_EXTRA
    raise ValueError("unknown target policy profile")
@lru_cache(None)
def lcb_library():
    import tempfile
    from katatank.play_selection_lcb import build
    tmp=tempfile.TemporaryDirectory()
    return tmp,build(tmp.name)
EXTRA={"target_profile","target_cpuct","target_coverage_profile","target_weights","target_utilities","target_priors","target_scales","target_int16","target_normalized"}
ROOT=Path(__file__).resolve().parents[1]
@lru_cache(None)
def verify_source():
    for path,oid in (
        ("cpp/search/searchresults.cpp","645e4e32102078e41ebde6698de0f2b54110070f"),
        ("cpp/program/play.cpp","0cf3f02e5c6cdfec4a1d42574006e51169e41010"),
        ("cpp/search/searchexplorehelpers.cpp","e650110f411ff325e064ab428953e32578e3f016"),
        ("cpp/configs/training/selfplay1.cfg","100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb")):
        got=subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/path)],text=True).strip()
        if got!=oid:raise RuntimeError("policy source drift "+path)
def policy_target(visits,weights,prior,utility,legal,scale,*,is_root=True,lcb=False,noise=False,go=False,subtract=0.,prune=1.,dll=None,lcb_children=None,seat=None,lcb_diagnostics=None,behavior_weights=False):
    """Scale and quantize exactly the bounded no-LCB subset.
    Each arm's backed weight is supplied, not an invented joint successor.
    Unsupported options throw; an all-zero/illegal root cannot enter learner.
    """
    verify_source()
    if noise or go or (lcb and (lcb_children is None or seat not in (0,1))):raise ValueError("unsupported target configuration")
    if type(is_root)!=bool or not np.isfinite([scale,subtract,prune]).all() or min(scale,subtract,prune)<0:raise ValueError("target configuration")
    v,w,p,u,legal=map(np.asarray,(visits,weights,prior,utility,legal))
    if not (v.ndim==1 and v.shape==w.shape==p.shape==u.shape==legal.shape) or v.dtype.kind!='i' or legal.dtype!=np.bool_ or not np.isfinite([v,w,p,u]).all() or min(v.min(),w.min(),p.min())<0 or np.any(np.abs(u)>1+1e-6) or np.any(v[~legal]) or np.any(w[~legal]) or np.any(p[~legal]) or np.any(w[v==0]) or np.any(u[v==0]) or not np.isclose(p.sum(),1,rtol=0,atol=1e-6) or not np.any(v>0):raise ValueError("target stats")
    idx=np.flatnonzero(v>0)
    if np.any(w[idx]<=0) or np.any(p[idx]<=0):raise ValueError("zero weight/prior visited")
    best=idx[np.argmax(w[idx]*np.maximum(0,v[idx]-1)/np.maximum(1,v[idx])+2*p[idx])]
    out=w.astype(np.float64).copy()
    if is_root:
        # Actual training uses compiled original helpers, source-pinned.
        # This independent equation is also used for archive validation.
        score=scale*p[best]/(1+w[best])+u[best] if dll is None else dll.kt_select(scale,p[best],w[best],u[best],1)
        for i in idx:
            if i==best:continue
            gap=score-u[i]
            inv=(1e100 if gap<=0 else max(0.,scale*p[i]/gap-1)) if dll is None else dll.kt_inverse(score,scale,p[i],u[i],1)
            out[i]=math.ceil(min(w[i],inv))
    if lcb:
        from katatank.play_selection_lcb import apply_lcb,Config
        if len(lcb_children)!=len(idx):raise ValueError("LCB children")
        for a,c in zip(idx,lcb_children):
            if c.edge_visits!=v[a] or c.visits!=v[a] or c.weight_sum!=w[a] or c.utility_mean!=u[a] or c.score_mean!=0 or c.score_sq_mean!=0:raise ValueError("LCB backing mismatch")
        pre=out[idx].copy()
        result=apply_lcb(lcb_library()[1],pre,lcb_children,float(w[best]),Config(enabled=True),player_count=2,seat=int(seat),stats_perspective='seat-self')
        out[idx]=result.weights
        if lcb_diagnostics is not None:lcb_diagnostics.update(indices=idx.tolist(),best_pre=int(best),best_lcb=None if result.best_eligible_index is None else int(idx[result.best_eligible_index]),reduced=pre.tolist(),adjusted=list(result.weights),lcb=list(result.lcb),radii=list(result.radii))
    maximum=out.max()
    if not 1e-50<maximum<1e40:raise ValueError("unsupported empty/overflow target")
    sub=min(subtract,maximum/64);cut=min(prune,maximum/64)
    out=np.where(out<cut,0,np.maximum(0,out-sub))
    maximum=out.max()
    if maximum<=0:raise ValueError("empty after prune")
    if behavior_weights:
        if lcb:raise ValueError("LCB forbidden in behavior weights")
        return out
    if maximum<10:out*=10/maximum
    if out.max()>30000:out*=30000/out.max()
    q=np.floor(out+.5).astype(np.int16) # C++ round, nonnegative
    if not q.any() or np.any(q[~legal]) or np.any(q[v==0]):raise ValueError("quantization support")
    return q,q.astype(np.float64)/q.sum()
def snapshot(search,visits,*,profile=None,diagnostics=None):
    """Snapshot actual completed arms, deterministic original FPU scaling."""
    from katatank import fpu_bridge as fpu
    from katatank.nn_features import encode
    n=search.root;w=np.zeros_like(visits,dtype=np.float64);u=w.copy();scale=np.zeros(len(visits));q=np.zeros_like(visits,dtype=np.int16);norm=w.copy()
    profile=search.policy_target_profile if profile is None else profile
    enabled=profile==LCB_PROFILE
    if profile not in (PROFILE,LCB_PROFILE):raise ValueError("target profile")
    if enabled and len(visits)!=2:raise ValueError("LCB 2P only")
    w2=w.copy();u2=w.copy()
    for i,arms in enumerate(n.arms):
        if not arms:continue
        s=n.stats[i]
        # Current marginal arm edge visits equal its own child visits by construction.
        children=[]
        for a,arm in sorted(arms.items()):
            snap=arm.snapshot(i,int(visits[i,a]))
            if snap['visits']!=visits[i,a]:raise RuntimeError("arm visit mismatch")
            w[i,a]=snap['childWeight'];u[i,a]=snap['utilityAvg']
            if enabled:
                from katatank.play_selection_lcb import ChildStats
                children.append(ChildStats.from_snapshot(snap,int(visits[i,a])))
                w2[i,a]=snap['weightSqSum'];u2[i,a]=snap['utilitySqAvg']
        _,_,_,stdev=fpu.evaluate(search.fpu,search.fp,int(s['visits']),s['weightSum'],s['utilityAvg'],s['utilitySqAvg'],n.initial[i]['utilityAvg'],1,True,1.)
        scale[i]=search.puct.kt_scale(w[i].sum(),stdev,*search.cpuct)
        diag={} if diagnostics is not None else None
        q[i],norm[i]=policy_target(visits[i],w[i],n.priors[i],u[i],encode(n.arena,i)[2],scale[i],dll=search.puct,lcb=enabled,lcb_children=children if enabled else None,seat=i,lcb_diagnostics=diag)
        if diagnostics is not None:diagnostics.append(diag)
    out=dict(target_weights=w,target_utilities=u,target_priors=n.priors.copy(),target_scales=scale,target_int16=q,target_normalized=norm)
    if enabled:out.update(target_weight_sq=w2,target_utility_sq=u2)
    return out
def raw_view(data):
    if data["schema"] not in (SCHEMA,INTEGRATED_SCHEMA):raise ValueError("target schema")
    return {**{k:v for k,v in data.items() if k not in EXTRA|LCB_EXTRA},"schema":RAW_SCHEMA}
def validate_reflected_stored_targets(data):
    """Validate an augmentation of an already settled, independently
    verified originating target, not a new LCB/search calculation."""
    from katatank.nn_features import ACTIONS
    perm=np.array([ACTIONS.index(dict(a,turn=-a['turn']) if 'turn' in a else a) for a in ACTIONS])
    origin=data.get("origin")
    if (data.get("source")!=REFLECTED_SOURCE or data.get("transform")!="x_reflection"
        or data.get("reflection_receipt_sha")!=REFLECTED_RECEIPT_SHA
        or not isinstance(origin,dict) or origin.get("schema")!=CONDITIONAL_SCHEMA):
        raise ValueError("stored reflection identity/origin")
    validate_targets(origin)
    for k in ("search_visits","search_q_wl","target_weights","target_utilities","target_priors","target_int16","target_normalized","target_weight_sq","target_utility_sq","legal"):
        if k not in origin or k not in data or not np.array_equal(data[k],origin[k][:,perm]):
            raise ValueError("stored target permutation mismatch "+k)
    for k in ("terminal_points","target_scales","seat","hero_seat","conditional_mode","corpus_receipt_sha","target_profile","target_cpuct","target_coverage_profile"):
        if not np.array_equal(data[k],origin[k]):raise ValueError("stored target scalar mismatch "+k)
    if not np.array_equal(data["chosen"],perm[origin["chosen"]]):raise ValueError("stored action permutation mismatch")
    # These are settled targets, so floating reduction/LCB tie order is never
    # re-run on the reflected index order. Inverse permutation is exact.
    if not np.array_equal(data["target_int16"][:,perm],origin["target_int16"]) or not np.array_equal(data["target_normalized"][:,perm],origin["target_normalized"]):
        raise ValueError("stored target inverse permutation mismatch")
    return data

def validate_targets(data):
    if data.get("schema")==REFLECTED_SCHEMA:return validate_reflected_stored_targets(data)
    if data["schema"] not in (SCHEMA,OFF_POLICY_SCHEMA,INTEGRATED_SCHEMA,CONDITIONAL_SCHEMA) or data["target_profile"] not in (PROFILE,LCB_PROFILE) or data["target_cpuct"] not in (1.,1.1) or data["target_coverage_profile"] not in ("baseline","upstream-selfplay1-coverage-diagnostic"):raise ValueError("unknown target policy profile")
    v=data["search_visits"];n=len(v)
    if data["schema"]==CONDITIONAL_SCHEMA:
        hero=data.get("hero_seat");mode=data.get("conditional_mode");receipt=data.get("corpus_receipt_sha")
        if (data.get("source")!=CONDITIONAL_SOURCE or hero not in (0,1) or mode not in ("control","guide")
            or receipt!=CONDITIONAL_CORPUS_SHA
            or data["seat"].shape!=(n,) or not np.all(data["seat"]==hero)
            or data["terminal_points"].shape!=(2,) or not np.isfinite(data["terminal_points"]).all()
            or not np.isin(data["terminal_points"],[0.,50.,100.]).all() or data["terminal_points"].sum()!=100.
            or data["target_profile"]!=LCB_PROFILE or data["target_cpuct"]!=1.1
            or (v<0).any() or (v[~data["legal"]]!=0).any() or not np.all(v.sum(1)==8)):
            raise ValueError("conditional one-seat processed PVT contract")
    for name in ("target_weights","target_utilities","target_priors","target_normalized","target_int16"):
        x=data[name]
        if x.shape!=v.shape or not np.isfinite(x).all() or x.dtype!=(np.int16 if name=="target_int16" else np.float64):raise ValueError("target field "+name)
    if data["target_scales"].shape!=(n,) or data["target_scales"].dtype!=np.float64:raise ValueError("scale")
    enabled=data["target_profile"]==LCB_PROFILE
    if enabled:
        for name in LCB_EXTRA:
            x=data[name]
            if x.shape!=v.shape or x.dtype!=np.float64 or not np.isfinite(x).all() or np.any(x[v==0]):raise ValueError("LCB moments")
    elif any(k in data for k in LCB_EXTRA):raise ValueError("unexpected LCB evidence")
    for i in range(n):
        children=None
        if enabled:
            from katatank.play_selection_lcb import ChildStats
            children=[ChildStats(int(v[i,a]),int(v[i,a]),float(data["target_weights"][i,a]),float(data["target_weight_sq"][i,a]),float(data["target_utilities"][i,a]),float(data["target_utility_sq"][i,a]),0.,0.) for a in np.flatnonzero(v[i])]
        q,p=policy_target(v[i],data["target_weights"][i],data["target_priors"][i],data["target_utilities"][i],data["legal"][i],data["target_scales"][i],lcb=enabled,lcb_children=children,seat=int(data["seat"][i]))
        if not np.array_equal(q,data["target_int16"][i]) or not np.array_equal(p,data["target_normalized"][i]):raise ValueError("target recomputation mismatch")
    return data
