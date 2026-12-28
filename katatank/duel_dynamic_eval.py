"""Stage-specific holdout on two newly generated geometries, never training.
Original own active rival, pure V2 current/PVT/sequence models or teacher
reference. Native full terminal and independently instrumented events.
"""
import argparse,hashlib,json,math,time,tempfile,statistics
from pathlib import Path
import numpy as np,torch
from katatank.duel_dynamic_course import arena,nsha,Teacher,Rival
from katatank.duel_provenance import identity
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.nn_features import encode_public,FEATURE_SCHEMA,ACTIONS
from katatank.duel_safe_fire import profile
from katatank.duel_forward_cert import certifier
from katatank.duel_flight_oracle import compiler,full_flight
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
FIRE=np.array([bool(q.get('fire')) for q in ACTIONS])
def h(b):return hashlib.sha256(b).hexdigest()
def js(p):return json.loads(p.read_bytes())
def save(p,z):p.write_text(json.dumps(z,indent=2)+'\n')
def run(row,seat,model,arm,oracle):
 a=arena(row);opp=Rival(row['index']);teacher=Teacher();tape=[];ev=[];shots=[];windows=[];decisions=[];times=[];first_damage=None;opened=None;trace=hashlib.sha256();motion=[0,0]
 while not a.terminal:
    acts=[None,None]
    for s in (0,1):
        o,c=a.observation(s);at=time.perf_counter()
        if s!=seat:acts[s]=opp.choose(o,c)
        elif arm=='teacher':acts[s]=teacher.choose(o,c)
        else:
            feat=encode_public(o,c);p=model([feat])[0];acts[s]=dict(ACTIONS[int(np.argmax(p))])
        if s==seat:times.append((time.perf_counter()-at)*1000)
    tick=a.tick;hp0=a.match.S.tanks[seat].hp
    if tick>=60:
        o,c=a.observation(seat)
        if opened is None:opened=dict(tick=tick,players=[dict(tank_type=q['tankType'],hp=q['hp'],max_hp=q['maxHp']) for q in o['players']])
        feat=encode_public(o,c);active=any(b['ownerId']==o['self']['id'] for b in o['bullets'])
        legal=bool(feat[2][FIRE].any()) and not active
        if legal:windows.append(dict(tick=tick,before_damage=first_damage is None))
        if acts[seat].get('fire'):
            gate=certifier(o,c)
            if not gate(acts[seat]) and not(acts[seat].get('move',0)==0 and acts[seat].get('turn',0)==0 and full_flight(o,c)[0]):raise ValueError('uncertified')
        if active and (acts[seat].get('fire') or acts[seat].get('move',0)!=0):raise ValueError('lock failure')
        for s in (0,1):motion[s]+=int(bool(acts[s].get('move',0) or acts[s].get('turn',0)))
        shadow=a.clone();lo=shadow.match.S.nextBulletId;_,emitted=physics(shadow,acts,seat);hi=shadow.match.S.nextBulletId
        if emitted:shots.append(dict(tick=tick,lo=lo,hi=hi,emitted=emitted))
        decisions.append(dict(tick=tick,legal_fire=legal,own_fire_request=bool(acts[seat].get('fire')),actual_new=emitted,own_damage_preceded=first_damage is not None))
    tape.append([tick,acts]);trace.update(json.dumps(acts,sort_keys=True,separators=(',',':')).encode()+b'\n');ev+=oracle.step(a,acts)
    if tick>=60 and a.native_state_bytes()!=shadow.native_state_bytes():raise ValueError('physics mismatch')
    if tick>=60 and a.match.S.tanks[seat].hp<hp0:first_damage=tick if first_damage is None else first_damage
 points,_=a.scores();own=[z for z in ev if z['owner']==seat and z['victim']!=seat];selfhits=[z for z in ev if z['owner']==seat and z['victim']==seat]
 return dict(index=row['index'],seat=seat,map=row['map_sha256'],scope='new synthetic dynamic holdout, independently generated geometry, own active rival only; no Baby or standard/official wins',arm=arm,outcome={100:'win',50:'draw',0:'loss'}[points[seat]],score=float(points[seat]),tick=a.tick,terminal_sha=nsha(a),trace_sha=trace.hexdigest(),initial=opened,windows=windows,first_damage_decision=first_damage,own_shots=sum(q['emitted'] for q in shots),shots=shots,hits=own,self_hits=selfhits,first_own_emission=shots[0]['tick'] if shots else None,second_own_emission=shots[1]['tick'] if len(shots)>1 else None,second_hit=own[1]['tick'] if len({z['projectile_id'] for z in own})>1 else None,motion_actions=motion,own_decision_count=len(times),peak_ms=max(times),p95_ms=float(np.percentile(times,95)),wall_scope='local in-process model timing, not server',decisions=decisions),tape
def main():
 p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--prereg',required=True);p.add_argument('--arm',choices=['base','pvt','sequence','teacher'],required=True);p.add_argument('--model');p.add_argument('--out',required=True);z=p.parse_args();torch.set_num_threads(1)
 if FEATURE_SCHEMA!='katatank-public-subcell-v2' or profile()!='locked-flight-2p-v3':raise ValueError('profile')
 plan=Path(z.plan);pr=js(Path(z.prereg));rows=[r for r in js(plan/'maps.json') if r['split']=='holdout'];assert [r['index'] for r in rows]==[6,7]
 if h((plan/'prereg.json').read_bytes())!=pr['course_plan_sha']:raise ValueError('plan')
 model=None;sha_model=None
 if z.arm!='teacher':
    t=load_checkpoint(z.model);model=ModelPrior(t.model);sha_model=h(Path(z.model).read_bytes())
    if sha_model!=pr['arms'][z.arm] or not {r['map_sha256'] for r in rows}.isdisjoint(t.state.get('tank_train_maps',[])):raise ValueError('heldout exposure')
 compiler();out=Path(z.out);out.mkdir(exist_ok=False);facts=[]
 with tempfile.TemporaryDirectory() as tmp:
    oracle=Oracle(tmp)
    for r in rows:
      for seat in (0,1):
        f,tape=run(r,seat,model,z.arm,oracle);raw=json.dumps(tape,separators=(',',':')).encode();path=out/f"{r['index']}-{seat}.json";path.write_bytes(raw)
        f.update(tape_sha=h(raw),source=identity(),model_sha=sha_model);facts.append(f);print(z.arm,r['index'],seat,f['outcome'],len(f['windows']),f['own_shots'],len(f['hits']),len(f['self_hits']),flush=True)
 save(out/'report.json',dict(arm=z.arm,prereg_sha=h(Path(z.prereg).read_bytes()),facts=facts))
if __name__=='__main__':main()
