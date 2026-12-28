"""Independent virtual-game moving-response beam teacher. OFFLINE ONLY.
Native state clones are used to generate courses, never deployment inputs.
All reached teacher actions must be legal under the public locked-flight mask.
Opponent is a separate deterministic own public actor, re-deciding for every
native state (not a frozen behavioral tape or external strategy).
"""
import argparse,collections,hashlib,json,math,tempfile,time,re
from pathlib import Path
import numpy as np,torch
from katatank.duel_frontload_course import geom,initial,sources,rival,native
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import identity
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.trajectory import ModelPrior,model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_forward_cert import certifier
from katatank.duel_flight_oracle import full_flight
from katatank.nn_model import forward
BASE='d51017619704236a5b78a80ece8188a45e739625f1c0178852c9309317398b6a'
DEPTH=4;BEAM=3;PLAN_END=540
def h(x):return hashlib.sha256(x).hexdigest()
def create():
 rng=np.random.default_rng(65122893);rows=[]
 for i in range(6):
  w,hh=1728,1152;cx,cy=864.,576.
  outline=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,hh),(0,hh))]
  walls=[dict(x1=x,y1=y,x2=u,y2=v,border=True) for (x,y),(u,v) in zip([(0,0),(w,0),(w,hh),(0,hh)],[(w,0),(w,hh),(0,hh),(0,0)])]
  # New open centers and independent peripheral barriers. No central cover
  # induced opponent self-hit win curriculum.
  for sx,sy in ((-1,-1),(1,1),(-1,1),(1,-1)):
   x=cx+sx*float(rng.integers(345,605));y=cy+sy*float(rng.integers(220,360))
   dx=float(rng.integers(-75,76));dy=float(rng.integers(45,105))*sy
   walls.append(dict(x1=x,y1=y,x2=x+dx,y2=y+dy,border=False))
  d=(172,220,172,220,172,220)[i];angle=float(rng.uniform(-math.pi,math.pi));u,v=math.cos(angle),math.sin(angle);sign=(-1 if i%2 else 1)
  p=(cx-u*d/2,cy-v*d/2);q=(cx+u*d/2,cy+v*d/2)
  m=dict(width=w,height=hh,outline=outline,walls=walls,nodes=[])
  rows.append(dict(index=i,map=m,map_sha256=geom(m),split='train' if i<4 else 'holdout',spawns=[dict(x=p[0],y=p[1],angle=angle+sign*.75),dict(x=q[0],y=q[1],angle=angle+math.pi-sign*.95)],seed=int(rng.integers(1,2**31))))
 return rows
def legal(o,c):
 if o['phase']=='preparation':return [int(x) for x in np.flatnonzero(encode_public(o,c)[2])]
 me=o['self'];active=any(b['ownerId']==me['id'] for b in o['bullets'])
 if active:return [i for i in range(7,len(ACTIONS)) if ACTIONS[i]['move']==0 and not ACTIONS[i]['fire']]
 gate=certifier(o,c);extra=full_flight(o,c)[0]
 return [i for i in range(7,len(ACTIONS)) if not ACTIONS[i]['fire'] or gate(ACTIONS[i]) or (extra and not ACTIONS[i]['move'] and not ACTIONS[i]['turn'])]
def step(a,seat,act):
 z=a.clone();moves=[None,None];moves[seat]=dict(ACTIONS[act]);moves[1-seat]=rival(*z.observation(1-seat));z.advance(moves);return z,moves
def rank(a,seat,initial_hp):
 # Exact bounded game movement and public projectile avoidance features.
 # This heuristic ranks hypothetical nodes; final accepted labels always
 # use exact emitted and damage events and real full terminal outcomes.
 if a.terminal:
    pts,_=a.scores();return 10000*(pts[seat]/100-.5)
 o,_=a.observation(seat);m=o['self'];e=next(x for x in o['players'] if x['id']!=m['id'])
 dx,dy=e['x']-m['x'],e['y']-m['y'];d=math.hypot(dx,dy);err=abs(math.remainder(math.atan2(dy,dx)-m['angle'],math.tau))
 enemyerr=abs(math.remainder(math.atan2(-dy,-dx)-e['angle'],math.tau))
 ownloss=initial_hp[0]-m['hp'];their_loss=initial_hp[1]-e['hp']
 # Distances are documented virtual chassis/contact geometry. No tuning on dev.
 q=900*their_loss-1300*ownloss-abs(d-46)-55*err+15*enemyerr
 for b in o['bullets']:
    if b['ownerId']==m['id']:continue
    vx,vy=b['vx'],b['vy'];rx,ry=m['x']-b['x'],m['y']-b['y']
    den=vx*vx+vy*vy;t=max(0.,min(.18,(rx*vx+ry*vy)/max(den,1.e-9)))
    md=math.hypot(rx-vx*t,ry-vy*t);q-=9*max(0.,25-md)
 return q
def choose(a,seat,prior):
 o,c=a.observation(seat);enc=encode_public(o,c);rootids=list(np.flatnonzero(enc[2]));fast=legal(o,c)
 if set(rootids)!=set(fast):raise ValueError('root legal mismatch')
 hp=[a.match.S.tanks[s].hp for s in (seat,1-seat)]
 base=a.clone();base_seq=[]
 for k in range(DEPTH):
    if base.terminal:break
    p=prior([encode_public(*base.observation(seat))])[0];j=int(np.argmax(p));base_seq.append(j);base,_=step(base,seat,j)
 bestbase=rank(base,seat,hp)
 beam=[(rank(a,seat,hp),(),a.clone())];alllayers=[]
 for depth in range(DEPTH):
    expand=[]
    for _,seq,ar in beam:
       if ar.terminal:expand.append((rank(ar,seat,hp),seq,ar));continue
       for j in legal(*ar.observation(seat)):
          ca,_=step(ar,seat,j);ss=seq+(j,);expand.append((rank(ca,seat,hp),ss,ca))
    all_layers=[dict(sequence=list(s),score=float(v),terminal=ar.terminal,terminal_or_state_sha=native(ar)) for v,s,ar in expand]
    all_layers.sort(key=lambda z:(-z['score'],z['sequence']));alllayers.append(all_layers)
    beam=sorted(expand,key=lambda v:(-v[0],v[1]))[:BEAM]
 best,seq,_=beam[0]
 # Baseline dynamic sequence is always included, and ties retain it.
 if best<=bestbase:seq=tuple(base_seq);best=bestbase
 return seq[0],dict(tick=a.tick,baseline_sequence=base_seq,baseline_score=bestbase,chosen_sequence=list(seq),chosen_score=float(best),all_layers=alllayers)
def game(orc,r,seat,model,teacher,collect=False):
 a=initial(r);prior=ModelPrior(model);events=[];tape=[];trees=[];rows=[];shots=0;eligible=0
 while not a.terminal:
    o,c=a.observation(seat);enc=encode_public(o,c);p=prior([enc])[0];base=int(np.argmax(p));idx=base
    if teacher and 60<=a.tick<PLAN_END:
        idx,tree=choose(a,seat,prior);trees.append(tree)
        if collect and idx!=base:rows.append((a.tick,enc,idx,base,any(b['ownerId']!=o['self']['id'] for b in o['bullets']),any(enc[2][k] and ACTIONS[k].get('fire') for k in range(len(ACTIONS)))))
    if not enc[2][idx]:raise ValueError('illegal selected')
    eligible+=int(any(enc[2][k] and ACTIONS[k].get('fire') for k in range(len(ACTIONS))))
    acts=[None,None];acts[seat]=dict(ACTIONS[idx]);acts[1-seat]=rival(*a.observation(1-seat))
    shadow=a.clone();_,n=physics(shadow,acts,seat);tick=a.tick;events+=orc.step(a,acts)
    if shadow.native_state_bytes()!=a.native_state_bytes():raise ValueError('emission oracle mismatch')
    shots+=n;tape.append([tick,acts])
 pts,_=a.scores();enemy=[e for e in events if e['victim']==seat and e['owner']!=seat];own=[e for e in events if e['victim']!=seat and e['owner']==seat];selfhit=[e for e in events if e['victim']==seat and e['owner']==seat];opp_self=[e for e in events if e['victim']!=seat and e['owner']!=seat]
 f=dict(score=float(pts[seat]),tick=a.tick,terminal=native(a),shots=shots,hits=len(own),self_hits=len(selfhit),enemy_hits=len(enemy),enemy_self_hits=len(opp_self),first_enemy=min((x['tick'] for x in enemy),default=None),first_own=min((x['tick'] for x in own),default=None),storm=int(a.match.S.stormHits[seat]),eligible=eligible,events=events)
 return tape,trees,rows,f
def run(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);root=Path(a.out);root.mkdir(exist_ok=False);code=identity()
 if code['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or code['fire_profile']!='locked-flight-2p-v3' or sha(a.checkpoint)!=BASE:raise ValueError('base')
 tr=load_checkpoint(a.checkpoint,expected_config='b2c16',expected_optimizer='SGD');m=tr.model.eval()
 if model_fingerprint(m)!='11e69a5006b0953d2e8a4611185aab5c2dcc6a7d0cb720181430079cef452912' or tr.swa_model is None:raise ValueError('R64 child model/SWA')
 rows=create();known,refs=sources(a)
 if len({r['map_sha256'] for r in rows})!=6 or known&{r['map_sha256'] for r in rows}:raise ValueError('geometry overlap')
 (root/'maps.json').write_text(json.dumps(rows,indent=2))
 plan=dict(source=code,base_sha=BASE,base_fingerprint=model_fingerprint(m),base_optimizer=tr.optimizer_name,base_swa=True,base_samples=tr.state['global_step_samples'],feature=FEATURE_SCHEMA,seed=65122893,train=[r['map_sha256'] for r in rows[:4]],holdout=[r['map_sha256'] for r in rows[4:]],known_exclusions=len(known),exclusion_sources=refs,depth=DEPTH,beam=BEAM,planning_stop_tick=PLAN_END,scope='native exact moving-response beam teacher, not deployable; own independently dynamic rival; no previous courses/tapes as training inputs',gate='at least one active own opponent hit more than baseline, score nondecrease, no self damage, and either improved terminal score or same-score longer survival and earlier active hit before first incoming hit; exclude enemy-only selfhit wins. Need positive games >=2 distinct maps and both seats represented, >=16 executed changed-action rows. No holdout before fit.')
 (root/'registration.json').write_text(json.dumps(plan,indent=2))
 accepted=[];facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  orc=Oracle(tmp)
  for r in rows[:4]:
   for seat in (0,1):
    folder=root/f"{r['index']}-{seat}";folder.mkdir();f=dict(index=r['index'],map=r['map_sha256'],seat=seat)
    for mode in ('baseline','teacher'):
       tape,trees,c,stat=game(orc,r,seat,m,mode=='teacher',True)
       tp=folder/(mode+'.json');tp.write_text(json.dumps(tape,separators=(',',':')));stat['tape_sha']=sha(tp)
       if mode=='teacher':
          rp=folder/'tree.json';rp.write_text(json.dumps(trees,separators=(',',':')));stat['tree_sha']=sha(rp)
       f[mode]=stat
    b,t=f['baseline'],f['teacher']
    positive=t['hits']>b['hits'] and t['score']>=b['score'] and t['self_hits']==0 and (t['score']>b['score'] or (t['tick']>b['tick'] and t['first_own'] is not None and (t['first_enemy'] is None or t['first_own']<t['first_enemy']))) and not(t['enemy_self_hits'] and t['hits']==0)
    # Every row is a real executed teacher action in the positive full game;
    # not a MCTS visit, not inferred from opponent behavior.
    if positive:
      for tick,enc,idx,base,visible,eligible in c:accepted.append((*enc,idx,t['score'],r['map_sha256'],seat,tick,visible,eligible))
    f.update(positive=positive,changed_rows=len(c),accepted_rows=len(c) if positive else 0)
    (folder/'report.json').write_text(json.dumps(f,indent=2));facts.append(f)
    print(f['index'],seat,'base/teacher',b['score'],t['score'],'hits',b['hits'],t['hits'],'self',t['self_hits'],'ticks',b['tick'],t['tick'],'accepted',f['accepted_rows'],flush=True)
    (root/'partial.json').write_text(json.dumps([dict(map=g['map'],seat=g['seat'],baseline_score=g['baseline']['score'],teacher_score=g['teacher']['score'],positive=g['positive'],accepted_rows=g['accepted_rows']) for g in facts],indent=2))
 support=dict(rows=len(accepted),maps=sorted({z[7] for z in accepted}),seats=sorted({z[8] for z in accepted}),positive_games=sum(x['positive'] for x in facts))
 report=dict(source=code,registration_sha=sha(root/'registration.json'),support=support,fit_allowed=len(accepted)>=16 and len(support['maps'])>=2 and support['seats']==[0,1],facts=[dict(index=x['index'],seat=x['seat'],report_sha=sha(root/f"{x['index']}-{x['seat']}"/'report.json')) for x in facts])
 (root/'report.json').write_text(json.dumps(report,indent=2))
 if accepted:
    cols=list(map(np.stack,zip(*accepted)));np.savez_compressed(root/'course.npz',**{str(k):v for k,v in enumerate(cols)})
 print(json.dumps(report),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);p.add_argument('--exclude',nargs='+',required=True);run(p.parse_args())
