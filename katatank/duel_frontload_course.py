"""New original-geometry virtual-game dynamic one-root course.
Never reads competitive evaluation states or actions. Full-terminal branch
labels strictly require improved actual terminal score plus no injury over a
fixed initial window (early clean win can end that window). No fake MCTS.
"""
import argparse,hashlib,json,math,tempfile,re,time,collections
from pathlib import Path
import numpy as np,torch
from katatank.duel_provenance import identity
from katatank.native_arena import NativeArena
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.trajectory import ModelPrior,model_fingerprint
from katatank.checkpoint import load_checkpoint,save_checkpoint
from katatank.duel_2p_pool import sha
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.nn_model import forward
BASE='1e812127ef3e1f9f60d5e4a8b5f958da013d958a78569dc63102f7d44e2b2eeb'
def h(b):return hashlib.sha256(b).hexdigest()
def native(ar):b,c=ar.native_state_bytes();return h(b+bytes(c))
def geom(m):return h(json.dumps(m,sort_keys=True,separators=(',',':')).encode())
def make():
 rng=np.random.default_rng(641228734);rows=[]
 for i in range(6):
  w,hg=1728,1152;cx,cy=864.,576.
  outline=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,hg),(0,hg))]
  walls=[dict(x1=x,y1=y,x2=u,y2=v,border=True) for (x,y),(u,v) in zip([(0,0),(w,0),(w,hg),(0,hg)],[(w,0),(w,hg),(0,hg),(0,0)])]
  # New randomized peripheral geometry, open combat center, actual walls.
  for sx,sy in ((1,1),(-1,-1),(1,-1)):
   x=cx+sx*float(rng.integers(315,590));y=cy+sy*float(rng.integers(205,350));dx=float(rng.integers(-65,66));dy=float(rng.integers(40,115))*sy
   walls.append(dict(x1=x,y1=y,x2=x+dx,y2=y+dy,border=False))
  # Predefined 2x2 middle/far and open/cover training design.
  # The earlier failed near course is a separate historical stratum.
  # Distances are ordinary game units, chosen from chassis/muzzle scale
  # before new play; no evaluation action/tape was consulted.
  strata=[(160,False,1),(160,True,-1),(240,False,-1),(240,True,1),(160,False,-1),(240,True,-1)]
  dist,covered,orientation=strata[i]
  angle=float(rng.uniform(-math.pi,math.pi));ux,uy=math.cos(angle),math.sin(angle)
  if covered:
   # A short offset obstacle intersecting the initial straight line;
   # never overlaps either full-radius spawn or its body.
   x=cx+ux*18;y=cy+uy*18;px,py=-uy,ux
   walls.append(dict(x1=x-45*px,y1=y-45*py,x2=x+75*px,y2=y+75*py,border=False))
  p=(cx-ux*dist/2,cy-uy*dist/2);q=(cx+ux*dist/2,cy+uy*dist/2)
  # Both spawn at true full HP. Orientation variants from independent RNG.
  a=angle+orientation*.75;b=angle+math.pi-orientation*.65
  m=dict(width=w,height=hg,outline=outline,walls=walls,nodes=[])
  rows.append(dict(index=i,split='train' if i<4 else 'holdout',map=m,map_sha256=geom(m),stratum=dict(distance=dist,cover=covered,orientation=orientation),spawns=[dict(x=p[0],y=p[1],angle=a),dict(x=q[0],y=q[1],angle=b)],seed=int(rng.integers(1,2**31))))
 return rows
def rival(o,c):
    # Original fully self-owned, dynamic public pursuit. No externally
    # supplied inputs, no opponent future action, no copied policy.
    if o['phase']=='preparation':return {}
    m=o['self'];e=next(z for z in o['players'] if z['id']!=m['id'])
    dx,dy=e['x']-m['x'],e['y']-m['y'];d=math.hypot(dx,dy);err=math.remainder(math.atan2(dy,dx)-m['angle'],math.tau)
    turning=max(-1.,min(1.,err/max(m['turnSpeed']/15,1e-9)))
    # Pure independent game chase, firing command legal but not guaranteed hit.
    # Fixed geometry at game chassis radii, not measured from test data.
    return dict(move=1 if d>62 else -1 if d<45 else 0,turn=turning,fire=bool(abs(err)<=m['turnSpeed']/15+.075 and d<=130))
def sources(a):
 files=[Path(x) for x in a.exclude]
 known=set();records=[]
 for p in files:
    b=p.read_bytes();known.update(re.findall(r'[0-9a-f]{64}',b.decode(errors='ignore')))
    j=json.loads(b)
    if isinstance(j,list):
        known.update(geom(x['map']) for x in j if isinstance(x,dict) and isinstance(x.get('map'),dict))
    records.append(dict(name=p.name,sha=h(b)))
 return known,records
def initial(r):return NativeArena(r['map'],r['spawns'],['scout','scout'],seed=r['seed'])
def player(model,ar,seat):
 o,c=ar.observation(seat);v=ModelPrior(model)([encode_public(o,c)])[0]
 return dict(ACTIONS[int(np.argmax(v))])
def full(orc,ar,model,seat,root_idx=None, root_move=None):
 a=ar.clone();events=[];tape=[];eligible=[];shots=0
 # ModelPrior only initialized once for each independent branch.
 policy=ModelPrior(model)
 while not a.terminal:
    acts=[None,None]
    o,c=a.observation(seat);enc=encode_public(o,c)
    v=policy([enc])[0];idx=int(np.argmax(v))
    if not tape and root_move is not None:
        if not enc[2][root_move]:raise ValueError('illegal root move')
        idx=root_move
    acts[seat]=dict(ACTIONS[idx]);acts[1-seat]=rival(*a.observation(1-seat))
    if any(enc[2][q] and ACTIONS[q].get('fire') for q in range(len(ACTIONS))):eligible.append(a.tick)
    # Independent original referee determines actual spawned projectile count.
    shadow=a.clone();_,n=physics(shadow,acts,seat)
    tick=a.tick;ev=orc.step(a,acts);events.extend(ev)
    if shadow.native_state_bytes()!=a.native_state_bytes():raise ValueError('projectile frame attribution state mismatch')
    shots+=n
    tape.append([tick,acts])
 pts,_=a.scores();enemy=[e for e in events if e['victim']==seat and e['owner']!=seat];selfhits=[e for e in events if e['victim']==seat and e['owner']==seat];own=[e for e in events if e['victim']!=seat and e['owner']==seat]
 return tape,dict(score=float(pts[seat]),terminal=native(a),tick=a.tick,first_enemy=min((x['tick'] for x in enemy),default=None),hits=len(own),self_hits=len(selfhits),enemy_hits=len(enemy),storm=int(a.match.S.stormHits[seat]),shots=shots,certified_ticks=eligible,events=events)
def course(a):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=Path(a.out);out.mkdir(exist_ok=False);code=identity()
 if code['dirty'] or FEATURE_SCHEMA!='katatank-public-subcell-v2' or code['fire_profile']!='locked-flight-2p-v3' or sha(a.checkpoint)!=BASE:raise ValueError('base')
 trainer=load_checkpoint(a.checkpoint);model=trainer.model.eval();rows=make();known,exclusions=sources(a)
 if known&{r['map_sha256'] for r in rows} or len({r['map_sha256'] for r in rows})!=6:raise ValueError('geometry overlap')
 (out/'maps.json').write_text(json.dumps(rows,indent=2))
 plan=dict(source=code,seed=641228734,base_sha=sha(a.checkpoint),base_fingerprint=model_fingerprint(model),feature=FEATURE_SCHEMA,known_exclusion_hashes=len(known),exclusions=exclusions,train=[r['map_sha256'] for r in rows[:4]],holdout=[r['map_sha256'] for r in rows[4:]],root_selection='On own baseline, choose one root per seat before first enemy hit; prefer at least 4 game decisions earlier, no visible hostile projectile; choose nearest to first-24 physical ticks under that criterion. If no such, use earliest legal battle root in previous12. No development tape.',branch='Every legal action at root, then both own dynamic public strategies choose on new observations to actual full terminal, no fixed tape continuation.',gate='terminal score strictly improves, zero own self injury, no injury in fixed first-hit+16 physical frame window (clean early terminal win can qualify). Need positive branches from >=2 distinct train map geometries, both seats collectively, at least4 roots before any fit; no holdout rescue.',opponent='self-owned independent public chase; no Baby access',design='previous near course 76-115 separate, 160 and 240 units fixed now; train 2x2 distance/cover with mirrored initial orientations; holdout two different fixed geometry strata; all negative outcomes retained',scope='four completely new training maps, two sealed-to-fit new test maps; both seats')
 (out/'registration.json').write_text(json.dumps(plan,indent=2))
 facts=[];train=[]
 with tempfile.TemporaryDirectory() as temp:
  orc=Oracle(temp)
  for r in rows[:4]:
   for seat in (0,1):
    key=f"{r['index']}-{seat}";folder=out/key;folder.mkdir();start=initial(r);tape,b=full(orc,start,model,seat);raw=json.dumps(tape,separators=(',',':')).encode();(folder/'baseline.json').write_bytes(raw);b['tape_sha']=h(raw)
    fact=dict(map=r['map_sha256'],index=r['index'],seat=seat,baseline=b,positive=False,branches=[])
    if b['first_enemy'] is not None and b['score']<100:
       first=b['first_enemy'];idx=next(i for i,(t,m) in enumerate(tape) if t<=first<t+4)
       ar=initial(r);roots=[]
       for i,(t,m) in enumerate(tape):
          if ar.tick!=t:raise ValueError('baseline replay')
          if max(0,idx-11)<=i<=idx and t>=60:
             o,c=ar.observation(seat);enc=encode_public(o,c)
             seen=any(x['ownerId']!=o['self']['id'] for x in o['bullets']);fire=any(enc[2][q] and ACTIONS[q].get('fire') for q in range(len(ACTIONS)))
             roots.append((i,ar.clone(),enc,seen,fire))
          ar.advance(m)
       if native(ar)!=b['terminal']:raise ValueError('replay')
       if roots:
          early=[v for v in roots if not v[3] and tape[v[0]][0]<=first-16];choose=min(early,key=lambda q:abs(tape[q[0]][0]-(first-24))) if early else roots[0]
          i,root,enc,visible,fire=choose;baseaction=tape[i][1][seat];baseidx=ACTIONS.index(baseaction);end=first//4*4+20
          fact.update(root_tick=root.tick,root_index=i,root_native=native(root),visible=visible,certified_fire=fire,baseline_action=baseidx,horizon=end,prefix_sha=h(json.dumps(tape[:i],separators=(',',':')).encode()))
          winner=[]
          for act in np.flatnonzero(enc[2]):
             act=int(act);tt,v=full(orc,root,model,seat,root_move=act);p=folder/f'action-{act}.json';bb=json.dumps(tt,separators=(',',':')).encode();p.write_bytes(bb)
             # Counterfactual from this verified prefix has own events only after root.
             hit_window=any(e['victim']==seat and e['tick']<end for e in v['events'])
             clean=not hit_window and not v['self_hits'] and v['storm']==int(root.match.S.stormHits[seat]) and (v['tick']>=end or v['score']==100)
             ok=act!=baseidx and v['score']>b['score'] and clean
             v.update(action_id=act,tape_sha=h(bb),positive=ok,window_clean=clean)
             if act==baseidx and (v['terminal']!=b['terminal'] or tt!=tape[i:]):raise ValueError('dynamic baseline action branch not reproducible')
             fact['branches'].append(v)
             if ok:winner.append(v)
          if winner:
             best=max(winner,key=lambda q:(q['score'],q['hits'],-q['action_id']));fact['positive']=True;fact['target']=best['action_id'];fact['target_score']=best['score'];train.append((enc,best['action_id'],best['score'],r['map_sha256'],seat))
    (folder/'report.json').write_text(json.dumps(fact,indent=2));facts.append(fact)
    print(key,'base',b['score'],'enemy first',b['first_enemy'],'branches',len(fact['branches']),'positive',fact['positive'],flush=True)
    (out/'partial.json').write_text(json.dumps([dict(index=f['index'],seat=f['seat'],map=f['map'],baseline_score=f['baseline']['score'],positive=f['positive'],branch_count=len(f['branches'])) for f in facts],indent=2))
 support=dict(roots=len(train),maps=sorted({x[3] for x in train}),seats=sorted({x[4] for x in train}))
 report=dict(source=code,registration_sha=sha(out/'registration.json'),support=support,train_games=8,fit_allowed=len(train)>=4 and len(support['maps'])>=2 and support['seats']==[0,1],scope='actual dynamic own-opponent course only; not heldout strength or Baby')
 (out/'report.json').write_text(json.dumps(report,indent=2))
 if train:
    xx=list(map(np.stack,zip(*(list(enc)+[act,score] for enc,act,score,_,__ in train))))
    np.savez_compressed(out/'positive.npz',**{str(i):x for i,x in enumerate(xx)})
 print(json.dumps(report),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);p.add_argument('--exclude',nargs='+',required=True);course(p.parse_args())
