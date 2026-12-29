"""Actual original-C positive/negative raw-opponent fixtures only."""
from katatank.duel_r136_raw_rival import *
from katatank.duel_r133_course import BASE,arena,geom,identity,read,dump,digest,sha,Oracle,frame_motion,physics,native_sha
from pathlib import Path
import json,torch,tempfile,math,numpy as np
OUT=BASE/'r136-raw';OLD=BASE/'r133-course'
def fixture(kind):
    w,h=320,250;pts=[(0,0),(w,0),(w,h),(0,h)]
    walls=[dict(x1=x,y1=y,x2=x1,y2=y1,border=True) for (x,y),(x1,y1) in zip(pts,pts[1:]+pts[:1])]
    if kind in ('positive','positive-grid'):sp=[dict(x=80.,y=16.02,angle=-.1 if kind=='positive' else -.015),dict(x=150.,y=16.02,angle=math.pi)]
    elif kind=='occluded':
        walls.append(dict(x1=117.,y1=0.,x2=117.,y2=80.,border=False))
        sp=[dict(x=80.,y=16.02,angle=-.015),dict(x=150.,y=16.02,angle=math.pi)]
    else:
        walls.append(dict(x1=200.,y1=70.,x2=200.,y2=180.,border=False))
        sp=[dict(x=160.,y=120.,angle=0.),dict(x=264.,y=120.,angle=math.pi)]
    # Simple valid open public graph around fixtures; baseline graph is not
    # used when enemy close, but map node records remain honest.
    nodes=[dict(id=0,x=48.,y=125.,neighbors=[1]),dict(id=1,x=272.,y=125.,neighbors=[0])]
    m=dict(width=w,height=h,outline=[dict(x=x,y=y) for x,y in pts],walls=walls,nodes=nodes)
    return dict(map=m,spawns=sp,seed=1361801+('positive','positive-grid','occluded','reflection').index(kind),types=['scout','scout'],map_sha=geom(m))
def test(kind,oracle):
    row=fixture(kind);a=arena(row);g=Graph(row['map'])
    for _ in range(15):a.advance([{},{}])
    o,c=a.observation(0);mask=encode_public(o,c)[2];raw,proof=choose(o,c,g,mask)
    fire_legal=[i for i,x in enumerate(ACTIONS) if mask[i] and x.get('fire')]
    if kind in ('positive','positive-grid'):
        assert not fire_legal and raw['fire'] and proof['used_raw']
        if kind=='positive':assert not any(x.get('move')==raw['move'] and x.get('turn')==raw['turn'] and x.get('fire')==raw['fire'] for x in ACTIONS[7:]),'must demonstrate continuous non-grid'
        command=raw
    elif kind=='occluded':
        assert not fire_legal and not proof['used_raw'] and not raw.get('fire',False)
        command=raw
    else:
        command=dict(move=0.,turn=0.,fire=True) # explicit legal risk probe, not strategy output
        assert not proof['used_raw'] and not fire_legal
    walls=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in row['map']['walls'])
    tape=[];events=[];frames=[];shots=[0,0];first=60
    for j in range(20):
        if a.terminal:break
        acts=[command if j==0 else {},{}];tick=a.tick;sh,ff=frame_motion(a,acts,walls);em=[]
        for s in (0,1):tmp=a.clone();_,n=physics(tmp,acts,s);assert tmp.native_state_bytes()==sh.native_state_bytes();em.append(n)
        ev=oracle.step(a,acts);assert sh.native_state_bytes()==a.native_state_bytes()
        shots=[x+y for x,y in zip(shots,em)];events+=ev;frames+=ff;tape.append(dict(tick=tick,actions=acts,emitted=em,events=ev,hp=[float(t.hp) for t in a.match.S.tanks[:2]],state_sha=native_sha(a)))
    hit=sum(q['owner']==0 and q['victim']==1 for q in events);selfh=sum(q['owner']==0 and q['victim']==0 for q in events)
    if kind in ('positive','positive-grid'):assert hit>=1 and selfh==0 and shots[0]==1
    if kind=='occluded':assert shots[0]==0 and hit==0
    if kind=='reflection':assert selfh>=1 and hit==0 and shots[0]==1 and any(q['bounces_before_damage']>0 for q in events if q['owner']==q['victim']==0)
    return dict(kind=kind,map=row,initial_public_sha=sha(json.dumps([o,c],sort_keys=True,separators=(',',':')).encode()),v3_fire_legal=fire_legal,raw_action=raw,proof=proof,executed_command=command,actual_shots=shots,actual_enemy_hits=hit,actual_self_hits=selfh,events=events,end_tick=a.tick,terminal=a.terminal,end_sha=native_sha(a),tape=tape,frames=frames,scope='stationary other finite original-C diagnostic, not universal safety or full game outcome; explicit reflection risk probe is not strategy output')
def register():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp);facts=[test(kind,oracle) for kind in ('positive','positive-grid','occluded','reflection')]
    dump(OUT/'fixture-report.json',dict(source=identity(),facts=facts,parameters=dict(muzzle=38,body_radius=16,bullets='5 except heavy6.5',physics=60,decision=15,reflection='source C exact; no direct shot safety claim'),scope='self-owned virtual game raw continuous opponent; physical legal request can hit despite conservative V3 zero, separate reflection negative retained. No Baby, no training, no actual full game.'))
    # Register existing actual R133 developer maps only, no other metadata.
    rows=read(OLD/'maps.json');assert len(rows)==4
    keys=[(i,s,a) for i in range(4) for s in (0,1) for a in ('v3-opponent','raw-opponent')]
    dump(OUT/'registration.json',dict(source=identity(),fixture_sha=digest(OUT/'fixture-report.json'),old_r133_maps_sha=digest(OLD/'maps.json'),old_r133_registration_sha=digest(OLD/'registration.json'),keys=keys,scope='16 predeclared same R133 already-seen developer maps x both own seats x opponent v3 vs uncensored public self-written raw. Own contact fixed V3, both keep Scout prep. Rival far graph baseline fixed; only raw direct finite opportunity and continuous movement/turn/fire candidate when found. No archived opponent actions or protected work. Original C true natural endings both clocks, shot origin, self/poison, clean solo vs simultaneous. Waiting approval; no full games started.'))
if __name__=='__main__':register()
