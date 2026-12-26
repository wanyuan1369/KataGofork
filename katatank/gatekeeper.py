"""Paired-seat local 2P research gate, based on original gatekeeper scoring.
No deployment, leaderboard, strength or automatic promotion authorization.
Each model searches its own decision using its own network, not the opponent's
private network; both actual chosen actions are applied to the same native state.
"""
import hashlib,math,re,subprocess
import numpy as np
from katatank.nn_model import ROOT
from katatank.nn_features import ACTION_COUNT,ACTIONS,encode
from katatank.simultaneous_search import NetworkEvaluator
SOURCE="cpp/command/gatekeeper.cpp"
OID="9b7ab4c38cb8708e4c85ded48c1f6f664c9fa743"
CONFIG="cpp/configs/training/gatekeeper1.cfg"
CONFIG_OID="03eb535eb7d66539b17c4235b17aa45d6700d645"
def upstream_defaults():
    for p,oid in ((SOURCE,OID),(CONFIG,CONFIG_OID)):
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/p)],text=True).strip()!=oid:
            raise RuntimeError("gatekeeper source drift: "+p)
    src=(ROOT/SOURCE).read_text()
    if "numCandidateWinPoints + 1e-10 < requiredCandidateWinProp * netAndStuff->numGamesTallied" in src:
        # The actual final branch uses netAndStuff->numCandidateWinPoints.
        pass
    if "netAndStuff->numCandidateWinPoints + 1e-10 < requiredCandidateWinProp * netAndStuff->numGamesTallied" not in src:
        raise RuntimeError("original final gate condition missing")
    cfg=(ROOT/CONFIG).read_text()
    return dict(games=int(re.search(r"^numGamesPerGating\s*=\s*(\d+)",cfg,re.M).group(1)),
        visits=int(re.search(r"^maxVisits\s*=\s*(\d+)",cfg,re.M).group(1)),
        search_threads=int(re.search(r"^numSearchThreads\s*=\s*(\d+)",cfg,re.M).group(1)),
        threshold=.5,draw=.5)
def gate_decision(points,threshold=.5):
    # Exact original final inequality, with tank 2P placement normalized to
    # 0, 0.5, 1. Complete paired maps only; no optional early stopping.
    p=tuple(points)
    if not p or len(p)%2 or any(type(v) not in (int,float) or v not in (0.,.5,1.) for v in p) or not math.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError("invalid paired gating results")
    score=sum(p);n=len(p)
    return dict(games=n,candidate_points=score,baseline_points=n-score,required=threshold,
        accepted_by_score=not(score+1e-10<threshold*n))
def digest(a):
    b,c=a.native_state_bytes()
    return hashlib.sha256(b+bytes(c)).hexdigest()
def play_pair_game(initial,candidate,baseline,make_search,seat,playouts,seed):
    if initial.n!=2 or initial.tick!=0 or initial.terminal or seat not in (0,1):
        raise ValueError("initial 2P match required")
    if not isinstance(candidate,NetworkEvaluator) or not isinstance(baseline,NetworkEvaluator):
        raise ValueError("network evaluators required")
    if type(seed)!=int or not 0<=seed<2**63 or type(playouts)!=int or not 1<=playouts<=10000:
        raise ValueError("seed or playout budget")
    candidate.verify();baseline.verify()
    a=initial.clone();rng=np.random.default_rng(seed);replay=[];evaluators=[baseline,baseline];evaluators[seat]=candidate
    while not a.terminal:
        actions=[{} for _ in range(2)];ids=[-1,-1]
        for i,e in enumerate(evaluators):
            if not a.match.S.tanks[i].alive:continue
            with make_search(e) as search:
                if search.evaluator is not e:raise ValueError("wrong model for seat")
                visits=search.run(a,playouts)[i]
            legal=encode(a,i)[2]
            if visits.shape!=(ACTION_COUNT,) or visits.sum()!=playouts or (visits<0).any() or (visits[~legal]!=0).any():
                raise RuntimeError("invalid gate search visits")
            ids[i]=int(rng.choice(ACTION_COUNT,p=visits.astype(np.float64)/playouts))
            actions[i]=dict(ACTIONS[ids[i]])
        replay.append(ids);a.advance(actions)
    candidate.verify();baseline.verify()
    pts,_=a.scores();p=float(pts[seat])/100
    if p not in (0.,.5,1.) or abs(sum(pts.values())-100)>1e-6:raise RuntimeError("unexpected 2P score")
    return dict(seat=seat,seed=seed,points=p,initial_hash=digest(initial),terminal_hash=digest(a),
        end_tick=a.tick,joint_replay=replay,candidate=candidate.fingerprint,baseline=baseline.fingerprint)
def evaluate_pairs(initials,candidate,baseline,make_search,*,playouts=150,threshold=.5,seed=123):
    """All maps, both seats; never stop before completing the pair schedule."""
    defaults=upstream_defaults()
    if type(seed)!=int or not 0<=seed<2**63:raise ValueError("seed")
    rows=[];seen=set()
    for idx,(map_id,initial) in enumerate(initials):
        if not isinstance(map_id,str) or not map_id or map_id in seen:raise ValueError("duplicate or missing map id")
        seen.add(map_id)
        for seat in (0,1):
            row=play_pair_game(initial,candidate,baseline,make_search,seat,playouts,seed+idx)
            rows.append(dict(map_id=map_id,**row))
    result=gate_decision([r["points"] for r in rows],threshold)
    return dict(**result,original_defaults=defaults,results=rows,scope="LOCAL_2P_RESEARCH_ONLY",promotion="NOT_AUTHORIZED")

def verify_pairs(report,initials,candidate,baseline,seed):
    """Check the scheduled seats and replay the recorded actions before selection."""
    rows=report["results"]
    if not initials or len(rows)!=2*len(initials):raise ValueError("incomplete pairs")
    for j,row in enumerate(rows):
        map_id,initial=initials[j//2]
        seat=j%2
        if (row["map_id"],row["seat"],row["seed"],row["initial_hash"],row["candidate"],row["baseline"])!=(
                map_id,seat,seed+j//2,digest(initial),candidate,baseline):
            raise ValueError("gate provenance")
        a=initial.clone()
        for joint in row["joint_replay"]:
            if a.terminal or len(joint)!=2:raise ValueError("invalid gate replay")
            for i,k in enumerate(joint):
                if type(k)!=int or not 0<=k<ACTION_COUNT or not encode(a,i)[2][k]:
                    raise ValueError("illegal gate action")
            a.advance([dict(ACTIONS[k]) for k in joint])
        if not a.terminal or a.tick!=row["end_tick"] or digest(a)!=row["terminal_hash"] or a.scores()[0][seat]/100!=row["points"]:
            raise ValueError("gate replay mismatch")
    score=gate_decision([r["points"] for r in rows])
    if any(report[k]!=v for k,v in score.items()):raise ValueError("gate score mismatch")
    # Report KataGo's inclusive boundary separately. A tied challenger does
    # not replace the incumbent in this local improvement experiment.
    return score["accepted_by_score"] and score["candidate_points"]>score["baseline_points"]
