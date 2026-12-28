"""Explicit no-promotion diagnosis on four ALREADY USED own-course maps.
Never access heldout map files. Six raw NN-only matched full game arms.
"""
import argparse,json,hashlib,tempfile
from pathlib import Path
import torch
from katatank.duel_multicourse_mix import eval_game
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import identity
from katatank.nn_features import FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.duel_event_oracle import Oracle
def main(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);source=identity();root=Path(a.models);course=Path(a.course);out=Path(a.out);out.mkdir(exist_ok=False)
 rep=json.load(open(root/'report.json'));reg=json.load(open(root/'registration.json'));creg=json.load(open(course/'registration.json'))
 if source['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or source['fire_profile']!='locked-flight-2p-v3' or rep['holdout_opened'] or rep['all_model_integrity_gate']:raise ValueError('diagnostic boundary')
 if sha(course/'train-maps.json')!=creg['train_file_sha']:raise ValueError('train file')
 maps=json.load(open(course/'train-maps.json'))[:4];mods=rep['models']
 if [x['map_sha256'] for x in maps]!=creg['train'][:4] or len(mods)!=6 or {(v['mode'],v['seed']) for v in mods}!={(m,s) for m in ('old','mixed') for s in (617,122803,671228)}:raise ValueError('coverage')
 keys=[dict(index=r['index'],map=r['map_sha256'],seed=r['seed'],spawns=r['spawns'],stratum=r['stratum'],seats=[0,1]) for r in maps]
 for v in mods:
    p=root/f"{v['mode']}-{v['seed']}"/'candidate.ckpt'
    if sha(p)!=v['checkpoint_sha'] or not v['full_resume_verified']:raise ValueError('checkpoint')
 plan=dict(source=source,prior_training_report_sha=sha(root/'report.json'),prior_gate_failed=True,prior_holdout_opened=False,course_registration_sha=sha(course/'registration.json'),train_maps_sha=sha(course/'train-maps.json'),maps=keys,models=[dict(mode=v['mode'],seed=v['seed'],checkpoint_sha=v['checkpoint_sha'],raw_fingerprint=v['raw_fingerprint'],swa_fingerprint=v['swa_fingerprint']) for v in mods],games=48,time_limit_ms=100,scope='Already-used first 4 own training-course maps only; raw NN public observations and independent own responsive rival. Matched both seats, all six models. No failure gate reversal, no promotion/learning/selection, no official Baby/no heldout access. All invalid rows retained.')
 (out/'registration.json').write_text(json.dumps(plan,indent=2))
 facts=[]
 with tempfile.TemporaryDirectory() as tmp:
    oracle=Oracle(tmp)
    for v in mods:
      model=load_checkpoint(root/f"{v['mode']}-{v['seed']}"/'candidate.ckpt').model.eval()
      if model_fingerprint(model)!=v['raw_fingerprint']:raise ValueError('model fingerprint')
      for r in maps:
       for seat in (0,1):
        tape,f=eval_game(oracle,r,seat,model)
        p=out/f"{v['mode']}-{v['seed']}-{r['index']}-{seat}.json";p.write_text(json.dumps(tape,separators=(',',':')))
        f.update(mode=v['mode'],seed=v['seed'],seat=seat,map=r['map_sha256'],index=r['index'],stratum=r['stratum'],checkpoint_sha=v['checkpoint_sha'],tape_sha=sha(p));facts.append(f)
        # Immediate append preserves all real rows even if interrupted.
        with (out/'matches.jsonl').open('a',buffering=1) as log:print(json.dumps(f,allow_nan=False),file=log)
        print(v['mode'],v['seed'],r['index'],seat,f['outcome'],f.get('shots'),f.get('hits'),f.get('self_hits'),f.get('enemy_self_hits'),flush=True)
 (out/'report.json').write_text(json.dumps(dict(source=source,registration_sha=sha(out/'registration.json'),matches_sha=sha(out/'matches.jsonl'),facts=facts,prior_gate_remains_failed=True,holdout_opened=False,promote=False),indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('models','course','out'):p.add_argument('--'+k,required=True)
 main(p.parse_args())
