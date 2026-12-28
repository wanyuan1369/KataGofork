"""Evaluate V2 short-only Numpy research actor on complete archived legal games only.
No opponent execution or new matches; changes/subset are counted, not hidden.
"""
import argparse,hashlib,json,collections,time,math,importlib.util
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.nn_features import encode_public,ACTIONS
from katatank.duel_provenance import identity,setup_id
from katatank.trajectory import ModelPrior
from katatank.checkpoint import load_checkpoint
from katatank.duel_numpy_subcell_export import NAME,WEIGHT
from katatank.native_arena import NativeArena
H=lambda b:hashlib.sha256(b).hexdigest()
def pack_stats(v):return {k:float(p) for k,p in zip(('p50','p95','p99','max'),np.quantile(v,(.5,.95,.99,1)))} if v else {}
def verify(w,mod,out,obsout):
 w=Path(w);cp=w/'v2-fire-fit-choice/candidate.ckpt';assert H(cp.read_bytes())==WEIGHT
 torch.set_num_threads(1);spec=importlib.util.spec_from_file_location('standalone',mod);ex=importlib.util.module_from_spec(spec);spec.loader.exec_module(ex)
 prior=ModelPrior(load_checkpoint(cp,expected_config='b2c16').model.eval());facts=[];sets={};samples={};timing=[]
 for label,log in [('normal',w/'normal-v2-fire-choice.jsonl'),('stage-near',w/'v2-fire-accept-choice/matches.jsonl')]:
  types=collections.Counter();errs=[];perdur=[];rows=[json.loads(z) for z in log.read_text().splitlines()]
  records=dict(load_maps(w/'private-fixtures/extra-dev-maps.json')) if label=='normal' else None
  for rr in rows:
   if rr['outcome']=='invalid':types['preserved_invalid']+=1;continue
   seat=rr['seat'];geo=rr['map_sha256'];r=records[geo] if records is not None else json.loads((w/'bridge-plan/3-near.json').read_bytes());assert setup_id(r)==rr['setup_sha256'] and rr['model_sha256']==WEIGHT
   path=(Path(str(log)+'.tapes')/(geo+'-'+str(seat)+'.json')) if records is not None else (log.parent/'tapes'/(str(seat)+'.json'));raw=path.read_bytes();assert H(raw)==rr['tape_file_sha256']
   a=new_arena(r);ct=collections.Counter();trace=hashlib.sha256()
   for tick,acts in json.loads(raw):
    assert tick==a.tick;o,c=a.observation(seat);f=encode_public(o,c);n=ex.encode_public(o,c);assert all(np.array_equal(f[i],n[i]) for i in (0,1,3,4));assert not np.any(n[2]&~f[2]);lost=np.flatnonzero(f[2]&~n[2]).tolist()
    assert all(ACTIONS[j]==dict(move=0,turn=0,fire=True) for j in lost)
    po=prior([f])[0];pn=prior([n])[0]
    t=time.perf_counter_ns();pp=ex.policy(o,c);ms=(time.perf_counter_ns()-t)/1e6;perdur.append(ms);timing.append(ms)
    err=float(np.abs(pn-pp).max());errs.append(err);assert np.isfinite(pp).all() and np.allclose(pn,pp,rtol=1e-5,atol=1e-5) and np.argmax(pn)==np.argmax(pp)
    # exact original V3 actions must reproduce tape, remove no mismatches silently
    assert ACTIONS[int(np.argmax(po))]==acts[seat]
    chosen=ACTIONS[int(np.argmax(pp))];ct.update(decisions=1,mask_changed=bool(lost),action_changed=(chosen!=acts[seat]),reference_fire=bool(acts[seat].get('fire')),standalone_fire=bool(chosen.get('fire')))
    phase=('battle' if tick>=60 else 'prep');key=label+'-'+phase
    if key not in samples:samples[key]=dict(o=o,c=c,action=chosen,original_full_v3=acts[seat],map=geo,seat=seat,tick=tick)
    trace.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n');a.advance(acts)
   st,ch=a.native_state_bytes();assert a.terminal and H(st+bytes(ch))==rr['terminal_state_sha256'] and trace.hexdigest()==rr['trace_sha256']
   types.update(ct);types['complete_tapes']+=1;facts.append(dict(label=label,seat=seat,map=geo,original_terminal_state=rr['terminal_state_sha256'],tape=H(raw),counts=dict(ct)))
  sets[label]=dict(counts=dict(types),max_abs_probability_error_against_same_short_mask=max(errs),standalone_call_ms=pack_stats(perdur),input_match_log_sha256=H(log.read_bytes()))
 # Constructed control: this original C full-flight state accepts stationary fire
 # outside short contact. It must be denied even if both pick same policy action.
 mp=dict(width=1728,height=1152,outline=[{'x':x,'y':y} for x,y in ((0,0),(1728,0),(1728,1152),(0,1152))],walls=[dict(x1=x,y1=120,x2=x,y2=850) for x in (320,400)],nodes=[])
 a=NativeArena(mp,[dict(x=360,y=300,angle=math.pi/4),dict(x=1300,y=900,angle=0)],['sniper','heavy'],seed=7)
 for i in range(15):a.advance([{},{}])
 o,c=a.observation(0);of=encode_public(o,c);nn=ex.encode_public(o,c);lost=np.flatnonzero(of[2]&~nn[2]).tolist();assert lost and not np.any(nn[2]&~of[2]) and all(ACTIONS[j]==dict(move=0,turn=0,fire=True) for j in lost)
 r=dict(source=identity(),scope=NAME,weight=WEIGHT,module_sha256=H(Path(mod).read_bytes()),new_games=0,results=sets,preexisting_tape_replay=facts,subset_counterexample=dict(removed_action_ids=lost,source='constructive game-only positive long certificate outside short range; global mask equality falsified'),overall_measured_ms=pack_stats(timing),verified_public_features=True,all_reference_actions_replayed=True,changed_semantics=True,limitations='A full trajectory replay advances the archived actions even if a candidate action differs. Match outcome of this changed actor is not inferred; no official resource test.')
 Path(out).write_text(json.dumps(r,indent=2)+'\n');Path(obsout).write_text(json.dumps(samples)+'\n')
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ['w','module','out','observations']:p.add_argument('--'+k,required=True)
 a=p.parse_args()
 if Path(a.out).exists() or Path(a.observations).exists():raise ValueError('immutable output')
 verify(a.w,a.module,a.out,a.observations)
