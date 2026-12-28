"""Full-match CPU integration stage. Private map JSON list, not website strength."""
import argparse,hashlib,json
from pathlib import Path
import torch
from katatank.nn_model import build_model
from katatank.native_arena import NativeArena
from katatank.trainer_step import TrainerStep
from katatank.synchronous_training import run_cycles
from katatank.trajectory import model_fingerprint
from katatank.duel_provenance import identity

def load_maps(path):
    maps=json.loads(Path(path).read_text())
    out=[];seen=set()
    for r in maps:
        if len(r['spawns'])!=2:raise ValueError('2P only')
        geo=hashlib.sha256(json.dumps(r['map'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if geo in seen:raise ValueError('duplicate geometry')
        seen.add(geo);out.append((geo,r))
    return out

def new_arena(r):
    return NativeArena(r['map'],r['spawns'],['scout','scout'],seed=int(r['seed'][:12],16))

def head_digest(model,name):
    h=hashlib.sha256()
    for k,t in sorted(dict(model.named_parameters()).items()):
        if k.startswith(name+'.'):
            h.update(k.encode());h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['maps','out']:p.add_argument('--'+k,required=True)
    p.add_argument('--seed',type=int,default=122803);p.add_argument('--games',type=int,default=1)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--samples',type=int,default=384)
    p.add_argument('--playouts',type=int,default=2);p.add_argument('--model',default='b2c16')
    a=p.parse_args();rows=load_maps(a.maps);code=identity()
    if not 1<=a.games<len(rows) or not 1<=a.threads<=8:raise ValueError('budget or missing holdout')
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    trainer=TrainerStep(build_model(a.model),8,swa_period=96);heads=('policy_head','value_head')
    trainer.state['tank_fire_profile']=code['fire_profile']
    before={h:head_digest(trainer.model,h) for h in heads}
    def provider(cycle):
        for i,(geo,r) in enumerate(rows[:a.games]):yield new_arena(r),geo,a.seed+i
    trainer,reports=run_cycles(trainer,a.model,a.out,provider,cycles=1,playouts=a.playouts,
        depth=2,min_rows=48,max_samples=a.samples,keep_rows=max(512,a.samples),
        seed=a.seed,max_memory_bytes=2*1024**3,progress=True,disk_window=True)
    after={h:head_digest(trainer.model,h) for h in heads}
    if any(before[h]==after[h] for h in heads):raise RuntimeError('policy/value parameters did not both change')
    facts=dict(source=code,model=a.model,train_geometry=[g for g,_ in rows[:a.games]],
        reserved_geometry=[g for g,_ in rows[a.games:]],heads_before=before,heads_after=after,
        after_fingerprint=model_fingerprint(trainer.model),reports=reports,
        scope='Local calibrated C referee; generated games are search selfplay, not opponent results.')
    Path(a.out,'2p-train.json').write_text(json.dumps(facts,indent=2)+'\n')
if __name__=='__main__':main()
