"""Replay R73 original C with fresh decisions & observations rather than trusting scores.
No timing inference: original external per-step wall clock wasn't recorded."""
import json,sys,tempfile,math,hashlib
from pathlib import Path
import numpy as np,torch
from katatank.duel_dynamic_course import arena,Rival,Teacher,nsha,maphash
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.nn_features import ACTIONS,encode_public,action_id
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.duel_flight_oracle import compiler
from katatank.duel_provenance import identity
H=lambda b:hashlib.sha256(b).hexdigest()
D=lambda f:json.loads(f.read_bytes())
def main(w):
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 p=w/'r73-motion-course';reg=D(p/'plan.json');q=D(p/'report.json');assert q['plan_sha']==H((p/'plan.json').read_bytes())
 weights=dict(initial=w/'r71-isolated-lineage/711228-init.ckpt',trained=w/'r71-own-generation/candidate.ckpt');assert {k:H(v.read_bytes()) for k,v in weights.items()}==reg['models']
 prior={k:ModelPrior(load_checkpoint(v).model) for k,v in weights.items()};compiler();checked=[]
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp)
  for g in q['facts']:
   gen=g['generation'];idx=g['index'];s=g['seat'];mode=g['mode'];r=reg['maps'][idx];assert r['map_sha256']==g['map']==maphash(r['map'])
   f=p/gen/f'{idx}-{s}-{mode}.json';assert H(f.read_bytes())==g['data_sha'];data=D(f);a=arena(r);rival=Rival(idx);teacher=Teacher();tape=data['tape'];rows={z[0]:z for z in data['rows']};events=[];emitted=0;first=None;error=0.
   for tick,j in tape:
    assert a.tick==tick and not a.terminal
    own,c=a.observation(s);other,q=a.observation(1-s);hp=a.match.S.tanks[s].hp
    if tick>=60:
     assert a.match.S.tanks[s].hp>0 and own['self']['tankType']==other['self']['tankType']=='cruiser'
     z=rows.pop(tick);feat=encode_public(own,c);m=prior[gen]([feat])[0];k=int(m.argmax());pick=k;fire=np.array([bool(x.get('fire')) for x in ACTIONS])
     assert k==z[1] and bool(z[4])==(first is None) and int(feat[2][fire].sum())==z[3]
     error=max(error,abs(float(m[fire].sum())-z[6]));assert error<1e-6
     if mode=='motion' and not fire[k]:
      v=dict(teacher.choose(own,c));v['fire']=False;candidate=action_id(v,False)
      if feat[2][candidate]:pick=candidate
     assert z[2]==pick and feat[2][pick] and j[s]==ACTIONS[pick] and rival.choose(other,q)==j[1-s]
     shadow=a.clone();_,e=physics(shadow,j,s);assert e==z[5];emitted+=e
    events.extend(oracle.step(a,j))
    if tick>=60:
     assert a.native_state_bytes()==shadow.native_state_bytes()
     if first is None and a.match.S.tanks[s].hp<hp:first=tick
   assert not rows and a.terminal and a.tick==g['tick'] and nsha(a)==g['terminal_sha'] and events==data['events'] and first==g['first_damage_tick'] and emitted==g['emissions']
   score=a.scores()[0];assert float(score[s])==g['score']
   checked.append(dict(generation=gen,index=idx,seat=s,mode=mode,map=g['map'],terminal_sha=nsha(a),data_sha=g['data_sha'],tick=a.tick,score=score,emitted=emitted,events=len(events),max_fire_mass_error=error,combat_rows=len(data['rows'])))
 return dict(scope='Actual complete original-C replay and current model proof verification; not original clock timing. Original R73 did not measure per-step wall deadlines.',source=identity(),registration_sha=H((p/'plan.json').read_bytes()),records=checked)
if __name__=='__main__':
 w=Path(sys.argv[1]);x=main(w)
 with (w/'r73-verified-motion/replay-result.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n')
 print(len(x['records']),max(z['max_fire_mass_error'] for z in x['records']))
