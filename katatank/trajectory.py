"""Native full-game trajectory collector, not a substitute KataGo trainer.
Policy priors are deliberately NOT recorded as search visit targets.
"""
import hashlib
import json
import numpy as np
from katatank.nn_features import encode,ACTIONS,ACTION_COUNT
from katatank.native_arena import NativeArena
from katatank.bench_archive import ARCHIVE_SHA,split_maps
import zipfile,gzip

SCHEMA="katatank-trajectory-v1"

def archive_arena(path,mode,map_index):
    # Training split only. Private maps and opponents stay on the user's machine.
    with open(path,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE_SHA:
            raise ValueError("archive hash mismatch")
    with zipfile.ZipFile(path) as z:
        maps=split_maps(z,mode,"train")
        if not 0<=map_index<len(maps):raise ValueError("training map index")
        name,ident=maps[map_index]
        row=json.loads(gzip.decompress(z.read(name)))
    return NativeArena(row["map"],row["spawns"],["scout"]*mode,seed=int(row["seed"][:12],16)),ident

def model_fingerprint(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        a=t.detach().cpu().contiguous().numpy()
        h.update(name.encode()+b"\0"+str(a.dtype).encode()+b"\0"+str(a.shape).encode()+b"\0"+a.tobytes())
    return h.hexdigest()

class ModelPrior:
    source="network_prior"
    def __init__(self,model):
        self.model=model.eval()
        self.fingerprint=model_fingerprint(model)
    def __call__(self,rows):
        import torch
        from katatank.nn_model import forward
        device=next(self.model.parameters()).device
        inputs=[torch.from_numpy(x).to(device) for x in map(np.stack,zip(*rows))]
        with torch.inference_mode():
            logits,_,_=forward(self.model,*inputs)
            return torch.softmax(logits[:,0,:],dim=1).cpu().numpy()

class UniformFixture:
    source="uniform_fixture"
    fingerprint="not-a-model"
    def __call__(self,rows):
        a=np.stack([r[2] for r in rows]).astype(np.float64)
        return a/a.sum(axis=1,keepdims=True)

def collect(arena,policy,seed,map_id,sample_stride=1):
    if arena.terminal or arena.tick!=0 or sample_stride<1 or not map_id:
        raise ValueError("expected initial nonterminal game, map ID and positive stride")
    if policy.source not in ("network_prior","uniform_fixture"):
        raise ValueError("unsupported policy source; never label priors as search visits")
    a=arena.clone();n=a.n;rng=np.random.default_rng(seed)
    records=[];decision=0
    raw,changes=a.native_state_bytes()
    game_id=hashlib.sha256(raw+bytes(changes)+str(seed).encode()+map_id.encode()+policy.fingerprint.encode()).hexdigest()
    while not a.terminal:
        seats=[i for i in range(n) if a.match.S.tanks[i].alive]
        rows=[encode(a,i) for i in seats]
        probs=np.asarray(policy(rows),dtype=np.float64)
        if probs.shape!=(len(seats),ACTION_COUNT) or not np.isfinite(probs).all() or (probs<0).any():
            raise ValueError("invalid policy")
        # All seat observations and priors are obtained before any action is applied.
        joint=[{} for _ in range(n)]
        for k,(i,row) in enumerate(zip(seats,rows)):
            legal=row[2];p=probs[k]
            if np.any(p[~legal]!=0) or not np.isclose(p.sum(),1,rtol=1e-6,atol=1e-7):
                raise ValueError("invalid legal policy")
            p=p/p.sum()
            chosen=int(rng.choice(ACTION_COUNT,p=p))
            joint[i]=dict(ACTIONS[chosen])
            if decision%sample_stride==0:
                records.append((a.tick,i,row,p.astype(np.float32),chosen))
        before=a.tick;a.advance(joint)
        if a.tick<=before and not a.terminal:raise RuntimeError("nonprogressing referee")
        decision+=1
    points,results=a.scores()
    ranks={r["seat"]:r["rank"] for r in results}
    outcome=np.zeros((n,3),np.float32)
    # Explicit raw pairwise outcome, in WIN, LOSS, TIE order.
    # For official linear placement points, win + tie/2 is the point fraction.
    for i in range(n):
        for j in range(n):
            if i!=j:outcome[i,0 if ranks[i]<ranks[j] else 1 if ranks[i]>ranks[j] else 2]+=1/(n-1)
        if abs(float(outcome[i,0]+outcome[i,2]/2)*100-points[i])>0.0001:
            raise RuntimeError("placement point mismatch")
    tick,seat,features,prior,chosen=zip(*records)
    spatial,global_input,legal,cell,prep=map(np.stack,zip(*features))
    indices=np.array(seat,dtype=np.int16)
    return dict(schema=np.array(SCHEMA),game_id=np.array(game_id),map_id=np.array(map_id),mode=np.array(n),
        source=np.array(policy.source),model_fingerprint=np.array(policy.fingerprint),seed=np.array(seed),
        end_tick=np.array(a.tick),decisions=np.array(decision),sample_stride=np.array(sample_stride),
        tick=np.array(tick,np.int32),seat=indices,spatial=spatial,global_input=global_input,legal=legal,
        cell=cell,prep=prep,prior=np.stack(prior),chosen=np.array(chosen,np.int16),
        terminal_points=np.array([points[i] for i in range(n)],np.float32),
        terminal_ranks=np.array([ranks[i] for i in range(n)],np.int16),pairwise_outcome=outcome[indices])

def save(path,data):
    # Exclusive creation avoids overwriting previously collected evidence.
    with open(path,"xb") as f:np.savez_compressed(f,**data)
def read(path):
    with np.load(path,allow_pickle=False) as z:
        if str(z["schema"])!=SCHEMA:raise ValueError("unknown schema")
        return {k:z[k] for k in z.files}

def value_smoke_loss(model,data):
    """Original cross_entropy on actual terminal placement-derived target.
    Not full KataGo Metrics: Go noResult is not a tie, so split pairwise
    ties equally into win and loss, leave noResult zero. Provisional tank
    objective only. No policy loss from priors or sampled actions.
    """
    import torch
    from katatank.nn_model import forward,verify
    verify()
    from katago.train.metrics_pytorch import cross_entropy
    device=next(model.parameters()).device
    sp,g,l,i,p=[torch.from_numpy(data[k]).to(device) for k in ("spatial","global_input","legal","cell","prep")]
    _,logits,_=forward(model,sp,g,l,i,p)
    pair=torch.from_numpy(data["pairwise_outcome"]).to(device)
    target=torch.stack((pair[:,0]+pair[:,2]*.5,pair[:,1]+pair[:,2]*.5,torch.zeros_like(pair[:,0])),dim=1)
    return cross_entropy(logits,target,1).mean()
