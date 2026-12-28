"""Opt-in action-sampling layer (not target production, not deployment).

Input: externally prepared non-LCB behavior selection weights in action
order, explicit current public legality, explicit temperature and known
independent uniform variate. This module never updates raw visits, root Q,
training policy targets or a real recorded behavior action.
"""
from dataclasses import dataclass,asdict
import math,struct
from typing import Optional

def _sum(xs):
    s=0.
    for x in xs:s+=x
    return s

def _finite(xs,name):
    out=tuple(float(x) for x in xs)
    if not out or any(not math.isfinite(x) for x in out):raise ValueError(name)
    return out

def _mask(values,name):
    # Tensor masks may be bool or binary 0/1, not signed policy sentinels.
    out=[]
    for v in values:
        if v not in (0,1):raise ValueError(name+' must be binary, not signed prior')
        out.append(bool(v))
    return tuple(out)

def go_temperature(*,halflife,early,late,current_turn,board_x,board_y):
    """Exact upstream *Go* schedule, with every mapping argument explicit.

    Not a Tank clock mapping/default. In upstream current_turn is max(0,
    initialTurnNumber+moveHistory.size()), area board.x_size*board.y_size.
    """
    if not all(math.isfinite(float(v)) for v in (halflife,early,late,current_turn,board_x,board_y)):
        raise ValueError('finite explicit Go-style schedule')
    if halflife<=0 or early<0 or late<0 or current_turn<0 or board_x<=0 or board_y<=0:
        raise ValueError('explicit positive area/halflife and nonnegative turn/temp')
    return late+(early-late)*math.pow(.5,(current_turn/halflife)*19./math.sqrt(board_x*board_y))

@dataclass(frozen=True)
class Prepared:
    raw_action_sampling_counts:tuple
    legal_mask:tuple
    candidate_mask:tuple
    prior_with_negative_sentinels:Optional[tuple]
    weights:tuple
    fallback:str
    masked_positive_indices:tuple

def prepare_legal_weights(raw_action_sampling_counts,legal_mask,*,candidate_mask=None,
                          prior_with_negative_sentinels=None,
                          allow_legal_prior_fallback=False):
    """Mask an already-constructed behavior weight vector.

    Never tries to implement getPlaySelectionValues weighting/reduction/LCB,
    root/pass/human rules or introduce missing child candidates. If callers
    mean raw visits rather than actual playSelectionValues, identify that
    explicitly in provenance. In Go a policy prior <0 denotes illegal;
    in Tank tensor=0 alone cannot establish legality, so explicit bool mask
    is authoritative and any passed negative sentinel is an additional veto.
    Suppressed/masked weights remain zero even at the fallback; no uniform
    fallback or relaxation of the game safety mask.
    """
    raw=_finite(raw_action_sampling_counts,'raw weights')
    legal=_mask(legal_mask,"legal mask")
    candidates=tuple(True for _ in raw) if candidate_mask is None else _mask(candidate_mask,"candidate mask")
    prior=None if prior_with_negative_sentinels is None else _finite(prior_with_negative_sentinels,'prior')
    if len(legal)!=len(raw) or len(candidates)!=len(raw) or prior is not None and len(prior)!=len(raw):raise ValueError('action shape')
    eligible=tuple(legal[i] and candidates[i] and (prior is None or prior[i]>=0) for i in range(len(raw)))
    masked=tuple(i for i in range(len(raw)) if not eligible[i] and raw[i]>0)
    weights=tuple(max(0.,raw[i]) if eligible[i] else 0. for i in range(len(raw)))
    fallback='selection_weights'
    # This threshold belongs to getPlaySelectionValues, not its temperature
    # kernel. Here the fallback is opt-in, restricted to explicit candidates.
    if max(weights)<=1e-50:
        if allow_legal_prior_fallback and prior is not None:
            weights=tuple(max(0.,prior[i]) if eligible[i] else 0. for i in range(len(raw)))
            fallback='legal_prior_after_zero_weight'
        if max(weights)<=1e-50:
            weights=tuple(0. for _ in raw);fallback='no_selectable_weight'
    return Prepared(raw,legal,candidates,prior,weights,fallback,masked)

@dataclass(frozen=True)
class Sample:
    processed_relative_weights:tuple
    normalized_probabilities:tuple
    chosen_index:Optional[int]
    deterministic_argmax:bool
    rng_consumed:bool
    known_random_variate:Optional[float]
    temperature:float
    only_below_prob:float

def choose_temperature(relative_probs,*,temperature,only_below_prob,known_random_variate=None):
    """Port of the scalar math in Search::chooseIndexWithTemperature.

    Given valid positive weight mass, upstream chooses strictly first argmax
    at <=1e-4 iff onlyBelowProb>=1, otherwise temperature-processes positive
    weights and does Rand::nextUInt. Known u substitutes ONLY that uniform
    variate, not original KataGo Rand state or game search seed.
    Without u on the stochastic branch, returns distribution and no sample.
    Zero/negative mass yields no action (upstream caller would return null).
    """
    raw=_finite(relative_probs,'relative weights');T=float(temperature);B=float(only_below_prob)
    u=None if known_random_variate is None else float(known_random_variate)
    if not math.isfinite(T) or T<0 or not math.isfinite(B) or not 0<=B<=1:raise ValueError('temperature/threshold')
    if u is not None and (not math.isfinite(u) or not 0<=u<1):raise ValueError('uniform variate in [0,1)')
    n=len(raw);mx=max(0.,max(raw));total=_sum(max(0.,v) for v in raw)
    if not math.isfinite(total):raise ValueError('nonfinite positive mass')
    if mx<=0 or total<=0:
        return Sample((0.,)*n,(0.,)*n,None,False,False,u,T,B)
    if T<=1.e-4 and B>=1.:
        k=max(range(n),key=lambda i:raw[i])  # stable first tie
        v=tuple(1. if i==k else 0. for i in range(n))
        return Sample(v,v,k,True,False,u,T,B)
    lm=math.log(mx);ls=math.log(total);lb=math.log(max(1.e-50,B))
    threshold=min(0.,lb+ls-lm)
    out=[]
    for v in raw:
        if v<=0:out.append(0.);continue
        rel=math.log(v)-lm
        if rel>=threshold:new=rel
        elif T==0:new=-math.inf
        else:new=(rel-threshold)/T+threshold
        out.append(math.exp(new))
    total=_sum(out)
    if not math.isfinite(total) or total<=0:raise ValueError('no processed mass')
    k=None
    if u is not None:
        d=u*total;cumulative=0.
        # exact strict comparison and last positive fallback used upstream.
        for i,v in enumerate(out):
            cumulative+=v
            if cumulative>d:k=i;break
        if k is None:k=next(i for i in range(n-1,-1,-1) if out[i]>0)
    return Sample(tuple(out),tuple(v/total for v in out),k,False,u is not None,u,T,B)

def sample_behavior(raw_action_sampling_counts,legal_mask,*,temperature,only_below_prob,
                    known_random_variate=None,candidate_mask=None,prior_with_negative_sentinels=None,
                    allow_legal_prior_fallback=False):
    p=prepare_legal_weights(raw_action_sampling_counts,legal_mask,candidate_mask=candidate_mask,
        prior_with_negative_sentinels=prior_with_negative_sentinels,allow_legal_prior_fallback=allow_legal_prior_fallback)
    return p,choose_temperature(p.weights,temperature=temperature,only_below_prob=only_below_prob,known_random_variate=known_random_variate)

def root_prior_temperature(prior_with_negative_sentinels,legal_mask,*,temperature):
    """Separate root-prior temperature transform; no Dirichlet noise.

    Corresponds only to the positive-policy path inside maybeAddPolicyNoiseAndTemp.
    Uses float32 intermediate/storage as upstream; preserves legal zero and
    negative sentinels. Authoritative Tank mask imposes -1 sentinel on any
    tensor-masked action; never changes search action temperature or labels.
    No default even if a Go cfg sets rootPolicyTemperature and early value.
    """
    x=_finite(prior_with_negative_sentinels,'prior');legal=_mask(legal_mask,"legal mask")
    T=float(temperature)
    if len(x)!=len(legal) or not math.isfinite(T) or T<=0:raise ValueError('positive prior temperature and shape')
    f32=lambda a:float(struct.unpack('f',struct.pack('f',a))[0])
    v=[f32(q) if legal[i] or q<0 else -1. for i,q in enumerate(x)]
    mx=max(v)
    if mx<=0:return None
    lm=math.log(mx);invT=1./T;total=0.
    for i,q in enumerate(v):
        if q>0:
            v[i]=f32(math.exp((math.log(q)-lm)*invT));total+=v[i]
    if total<=0:return None
    return tuple(f32(q/total) if q>=0 else q for q in v)

def provenance_record(*,prepared,sample,behavior_action,policy_target,root_q,
                      sampling_weight_source,behavior_source):
    """Recorded real behavior is supplied independently, never overwritten.

    Sampling may be a counterfactual audit of historical visited rows. Policy
    target and Q are separately copied, never normalized/temperature-adjusted.
    Caller must not infer actual historical stochastic variate from this.
    """
    return dict(schema='katatank-behavior-temperature-audit-v1',
                real_behavior_action=behavior_action,behavior_source=behavior_source,
                sampling_weight_source=sampling_weight_source,
                raw_action_sampling_counts=prepared.raw_action_sampling_counts,
                legal_mask=prepared.legal_mask,candidate_mask=prepared.candidate_mask,
                prior_with_negative_sentinels=prepared.prior_with_negative_sentinels,
                masked_positive_indices=prepared.masked_positive_indices,
                effective_sampling_weights=prepared.weights,fallback=prepared.fallback,
                counterfactual_action_sample=asdict(sample),policy_target=tuple(policy_target),
                root_q=tuple(root_q))
