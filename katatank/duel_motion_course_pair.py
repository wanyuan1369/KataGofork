"""Full own-game paired motion intervention, not deployed or a training target.
Both frozen generations use the same legal V3 masks and fixed cruiser type.
Only movement/turn of a non-firing neural action may change; firing request
and actual firing action remain exactly the network's own. No opponent source.
"""
import argparse,hashlib,json,math,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_dynamic_course import arena,Teacher,Rival,maphash,nsha
from katatank.duel_provenance import identity
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.nn_features import ACTIONS,encode_public,action_id
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.duel_flight_oracle import compiler
FIRE=np.array([bool(q.get('fire')) for q in ACTIONS])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,z):Path(p).write_text(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n')
def maps():
 out=[]
 for i in range(4):
  w,h=1728,1152
  outline=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,h),(0,h))]
  walls=[dict(x1=0,y1=0,x2=w,y2=0,border=True),dict(x1=w,y1=0,x2=w,y2=h,border=True),dict(x1=w,y1=h,x2=0,y2=h,border=True),dict(x1=0,y1=h,x2=0,y2=0,border=True)]
  walls += [dict(x1=137+31*i,y1=240,x2=137+31*i,y2=461,border=False),dict(x1=1171-19*i,y1=893,x2=1527,y2=893,border=False)]
  d=(94,146,234,338)[i];theta=(29+43*i)*math.pi/180;offset=(.23,-.31,.43,-.51)[i]
  dx=d*math.cos(theta)/2;dy=d*math.sin(theta)/2
  m=dict(width=w,height=h,outline=outline,walls=walls,nodes=[])
  out.append(dict(index=i,map=m,map_sha256=maphash(m),seed=7312829+103*i,spawns=[dict(x=864-dx,y=576-dy,angle=theta+offset),dict(x=864+dx,y=576+dy,angle=theta+math.pi-offset)],split='new-own-research'))
 return out
def prep(o):
 return {'tankType':'cruiser'} if o['self']['canChangeTankType'] and o['self']['tankType']!='cruiser' else {}
def run(r,seat,model,mode,oracle,out):
 a=arena(r);rival=Rival(r['index']);teacher=Teacher()
 ev=[];tape=[];rows=[];shots=[];first=None;changed=0;seconds=time.monotonic()
 while not a.terminal:
  o,c=a.observation(seat);e,ec=a.observation(1-seat);tick=a.tick
  if tick<60:
   own=prep(o);opp=prep(e)
  else:
   feat=encode_public(o,c);p=model([feat])[0];raw=int(p.argmax());chosen=raw;own=dict(ACTIONS[raw]);opp=rival.choose(e,ec)
   if mode=='motion' and not FIRE[raw]:
    proposed=dict(teacher.choose(o,c));proposed['fire']=False
    k=action_id(proposed,False)
    if feat[2][k]:chosen=k;own=dict(ACTIONS[k])
   assert feat[2][chosen] and bool(FIRE[raw])==bool(FIRE[chosen])
   # Never alter any firing network decision.
   assert not FIRE[raw] or chosen==raw
   changed+=int(chosen!=raw)
   act=[None,None];act[seat]=own;act[1-seat]=opp
   shadow=a.clone();_,emitted=physics(shadow,act,seat)
   if emitted:shots.append(dict(tick=tick,emitted=emitted))
   rows.append([tick,raw,chosen,int(feat[2][FIRE].sum()),int(first is None),emitted,round(float(p[FIRE].sum()),8),round(math.hypot(o['self']['x']-e['self']['x'],o['self']['y']-e['self']['y']),4)])
  act=[None,None];act[seat]=own;act[1-seat]=opp;tape.append([tick,act]);hp=a.match.S.tanks[seat].hp;ev+=oracle.step(a,act)
  if tick>=60:
   assert a.native_state_bytes()==shadow.native_state_bytes()
   if first is None and a.match.S.tanks[seat].hp<hp:first=tick
 pts,_=a.scores();hits=[z for z in ev if z['owner']==seat and z['victim']!=seat];selfhits=[z for z in ev if z['owner']==z['victim']==seat]
 file=out/f'{r["index"]}-{seat}-{mode}.json';dump(file,dict(tape=tape,rows=rows,events=ev,columns=['tick','network_action','executed_action','legal_fire_count','before_first_damage','emitted','network_fire_mass','distance']))
 return dict(index=r['index'],seat=seat,mode=mode,map=r['map_sha256'],tick=a.tick,outcome={100:'win',50:'draw',0:'loss'}[pts[seat]],score=float(pts[seat]),first_damage_tick=first,windows=sum(q[3]>0 for q in rows),pre_damage_windows=sum(q[3]>0 and q[4] for q in rows),requests=sum(bool(FIRE[q[1]]) for q in rows),emissions=sum(q['emitted'] for q in shots),hits=len(hits),selfhits=len(selfhits),changed_motion=changed,terminal_sha=nsha(a),data_sha=sha(file),seconds=time.monotonic()-seconds)
def main(w,out):
 torch.set_num_threads(1);models={'initial':w/'r71-isolated-lineage/711228-init.ckpt','trained':w/'r71-own-generation/candidate.ckpt'}
 expected={'initial':'d5a19454b1dd63ad96cd2c784a11505801853024b19add907e73520955e28f66','trained':'e2294e4166e294c66f2ea8b61127d057ee7c70a0462d6f8c77dd989c26efee82'}
 ts={k:load_checkpoint(v) for k,v in models.items()};assert {k:sha(v) for k,v in models.items()}==expected
 rs=maps();known=set().union(*(set(t.state.get('tank_train_maps',[])) for t in ts.values()));assert len({r['map_sha256'] for r in rs})==4 and known.isdisjoint(r['map_sha256'] for r in rs)
 out.mkdir(exist_ok=False);dump(out/'plan.json',dict(source=identity(),models=expected,maps=rs,known_train=sorted(known),scope='full 32 own local original-C games, four newly generated geometries, each seat and model pair; both players same cruiser. Only non-firing neural motion can be modified by previously existing own public two-step geometric teacher (candidate move/turn accepted only by same V3 mask; fire bit unchanged; all firing actions untouched). Own active rival same course variant; no Baby, standard, blind or deployment claim.',schedule=[[k,r['index'],s,m] for k in models for r in rs for s in (0,1) for m in ('pure','motion')]))
 compiler();facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  oracle=Oracle(tmp)
  for k,t in ts.items():
   d=out/k;d.mkdir();model=ModelPrior(t.model)
   for r in rs:
    for s in (0,1):
     for mode in ('pure','motion'):
      record=run(r,s,model,mode,oracle,d);record['generation']=k;facts.append(record);dump(out/'partial.json',facts);print(record,flush=True)
 dump(out/'report.json',dict(plan_sha=sha(out/'plan.json'),facts=facts))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(Path(a.root),Path(a.out))
