"""Offline reconstruction of exact fixed-scout, pure NN battle actions."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_provenance import identity,setup_id
from katatank.duel_2p_pool import sha
from katatank.duel_fire_funnel import physics
from katatank.nn_features import FEATURE_SCHEMA,encode_public,ACTIONS
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.duel_learning_binding import *
def main():
 p=argparse.ArgumentParser()
 for k in ('maps','eval','checkpoint','out','mode'):p.add_argument('--'+k,required=True)
 p.add_argument('--archive-mode',action='store_true');a=p.parse_args();torch.set_num_threads(1);code=identity();model_sha=sha(a.checkpoint)
 if FEATURE_SCHEMA!=FEATURE or code['dirty'] or model_sha!=WEIGHTS[a.mode]:raise ValueError('wrong frozen learning inference')
 bind=None if a.archive_mode else binding(model_sha,code,a.mode);model=ModelPrior(load_checkpoint(a.checkpoint).model);maps=dict(load_maps(a.maps));d=Path(a.out);d.mkdir(exist_ok=False);hist=collections.Counter();metrics=collections.Counter();seen=0;invalid=0
 with (d/'decisions.jsonl').open('x') as out:
  for line in Path(a.eval).read_text().splitlines():
   f=json.loads(line);g,s=f['map_sha256'],f['seat'];r=maps[g]
   if a.archive_mode:
    if f.get('archive_ingest') is not True or f.get('archive_original_sha256')!=ARCHIVE_SHA[a.mode] or f.get('audit_source')!=code or f['source']['commit']!=ARCHIVE_COMMIT or f['source']['tree']!=ARCHIVE_TREE:raise ValueError('archive audit binding')
    expected_bind=binding(model_sha,f['source'],a.mode)
    if bind is None:bind=expected_bind
    if bind!=expected_bind:raise ValueError('mixed archive source')
   if (not a.archive_mode and f['source']!=code) or f['policy_binding']!=bind or f['setup_sha256']!=setup_id(r) or f['model_sha256']!=model_sha or f.get('feature_schema')!=FEATURE or f.get('prep_profile')!='fixed-scout' or f.get('profile_ablation') is not False:raise ValueError('learning source/policy/map binding')
   if f['outcome']=='invalid':invalid+=1;continue
   fn=Path(a.eval+'.tapes')/(g+'-'+str(s)+'.json')
   if sha(fn)!=f['tape_file_sha256'] or f['tape_policy_sha256']!=tape_binding(bind,f['tape_file_sha256'],f['trace_sha256']):raise ValueError('tape binding')
   ar=new_arena(r);trace=hashlib.sha256()
   for tick,acts in json.loads(fn.read_bytes()):
    if tick!=ar.tick:raise ValueError('tick mismatch')
    o,c=ar.observation(s);prep=o['phase']=='preparation';legal=encode_public(o,c)[2];eligible=False
    if prep:expected={};reason='preparation'
    else:
     feat=encode_public(o,c);prior=model([feat])[0];i=int(np.argmax(prior));expected=ACTIONS[i]
     if not legal[i] or not np.isfinite(prior).all():raise ValueError('illegal network argmax')
     eligible=any(legal[j] and x.get('fire') for j,x in enumerate(ACTIONS));reason='certified' if eligible else 'no_public_certificate'
    if expected!=acts[s]:raise ValueError('pure NN reconstruction differs from tape')
    sub,emit=physics(ar,acts,s);trace.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n');requested=bool(expected.get('fire'))
    row=dict(map=g,seat=s,tick=tick,reason=reason,requested=requested,action=expected,reconstructed_action=expected,policy_sha256=bind['policy_sha256'],learning_arm=a.mode,certified_window=eligible,selected_certificate='public-legal-mask' if requested else None,emitted=emit)
    if not prep:
     hist[reason]+=1
     for k,v in [('actual_requested',requested),('actual_emitted',emit),('certified_window',eligible),('certified_not_requested',eligible and not requested)]:metrics[k]+=int(v)
    out.write(json.dumps(row,separators=(',',':'))+'\n');seen+=1
   raw,cc=ar.native_state_bytes()
   if hashlib.sha256(raw+bytes(cc)).hexdigest()!=f['terminal_state_sha256'] or trace.hexdigest()!=f['trace_sha256']:raise ValueError('terminal/trace mismatch')
 (d/'report.json').write_text(json.dumps(dict(schema='katatank-pure-nn-learning-funnel-v1',learning_arm=a.mode,archive_ingest=a.archive_mode,audit_source=code,policy_binding=bind,model_sha256=model_sha,source_eval_sha256=sha(a.eval),active_decisions=sum(hist.values()),attribution=dict(hist),metrics=dict(metrics),verified_action_decisions=seen,invalid_games=invalid,actual_deployment_search='none; fixed scout preparation, pure greedy legal NN battle',decisions_sha256=sha(d/'decisions.jsonl')),indent=2)+'\n')
if __name__=='__main__':main()
