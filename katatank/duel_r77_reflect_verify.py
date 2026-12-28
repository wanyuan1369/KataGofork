"""Observed native C x-axis reflection audit for fixed R75 complete tapes.
Not a general referee symmetry theorem and no new independently played games.
Reject complete augmentation corpus if any state, event, mask, target mismatch.
"""
import argparse,collections,ctypes as C,gzip,json,math,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup
from katatank.duel_frontload_course import initial,native,geom
from katatank.duel_provenance import identity
from katatank.nn_features import encode,ACTIONS,FEATURE_SCHEMA
from katatank.native_arena import action
from katatank.referee_build import load
from katatank.duel_event_oracle import Oracle
from katatank.policy_target_schema import CONDITIONAL_SCHEMA,CONDITIONAL_SOURCE,LCB_PROFILE,validate_targets
from katatank.td_targets import build_td,mixture,factors
from katatank.duel_r70_fire_coverage import sha,FIRE
from katatank.duel_r75_conditional_fit import FULL,REG,INDEP,OWN,FP
TOL_POS=1e-8;TOL_ANGLE=1e-10;TOL_OTHER=1e-10
def mirror_action(a):
 b=dict(a)
 if 'turn' in b:b['turn']=-b['turn']
 return b
PERM=np.array([ACTIONS.index(mirror_action(a)) for a in ACTIONS]);require(np.array_equal(PERM[PERM],np.arange(len(ACTIONS))),'involution')
def mirror_map(row):
 m=row['map'];W=float(m['width']);require(set(m)=={'width','height','outline','walls','nodes'},'unsupported map fields')
 def point(p):
  require(set(p)=={'x','y'},'unknown outline/node direction')
  return dict(x=W-float(p['x']),y=p['y'])
 # Keep wall iteration index; swap endpoint order to preserve normal convention
 # in C's exact-centreline normal fallback under reflection.
 walls=[]
 for w in m['walls']:
  require(set(w)=={'x1','y1','x2','y2','border'},'unknown wall fields')
  walls.append(dict(x1=W-w['x2'],y1=w['y2'],x2=W-w['x1'],y2=w['y1'],border=w['border']))
 z=dict(width=m['width'],height=m['height'],outline=[point(p) for p in m['outline'][::-1]],walls=walls,nodes=[point(p) for p in m['nodes']])
 sp=[]
 for t in row['spawns']:
  require(set(t)=={'x','y','angle'},'spawn fields')
  sp.append(dict(x=W-t['x'],y=t['y'],angle=math.pi-t['angle']))
 return dict(index=row['index'],map=z,map_sha=geom(z),spawns=sp,seed=row['seed'])
def cmp(a,b,err):
 S,T=a.match.S,b.match.S;W=float(S.width)
 def disc(name,x,y):
  if x!=y:raise ValueError(f"tick{S.tick} discrete {name}: {x} != {y}")
 def near(name,x,y,tol=TOL_OTHER):
  d=abs(float(x)-float(y));err[name]=max(err.get(name,0.),d)
  if not math.isfinite(d) or d>tol:raise ValueError(f"tick{S.tick} physical {name}: {x} != {y}, abs {d}")
 for f in ('tick','maxTick','nTanks','nWalls','nOutline','tieSeat','pickupAvail','pickupClaimedBy','nextBulletId'):
  disc(f,getattr(S,f),getattr(T,f))
 for f in ('width','height','cy','inrad','stormStart','holdS','holdE','stormEnd','holdScale','finalScale','pickupY','pickupContact'):near(f,getattr(S,f),getattr(T,f))
 near('cx',W-S.cx,T.cx,TOL_POS);near('pickupX',W-S.pickupX,T.pickupX,TOL_POS);disc('changes',a.match.changes_left,b.match.changes_left);disc('terminal',a.terminal,b.terminal)
 for i in range(S.nTanks):
  x,y=S.tanks[i],T.tanks[i];near('tank_x',W-x.x,y.x,TOL_POS);near('tank_y',x.y,y.y,TOL_POS);near('tank_angle',math.remainder(x.angle+y.angle-math.pi,math.tau),0.,TOL_ANGLE)
  near('tank_tn',x.tn,-y.tn)
  for f in ('mv','moveSpeed','turnSpeed','bulletSpeed'):near(f,getattr(x,f),getattr(y,f))
  for f in ('fire','alive','hp','maxHp','maxBullets','inFlight','cooldown','outTicks','contactAcc','kills','elimTick','ammoAtElim','tankType'):
   disc('tank_'+f,getattr(x,f),getattr(y,f))
  disc('stormHits',S.stormHits[i],T.stormHits[i]);disc('shooter',S.shooter[i],T.shooter[i])
 for i in range(len(S.bullets)):
  x,y=S.bullets[i],T.bullets[i]
  disc('bullet_active',x.active,y.active)
  if not (x.active or x.r>0 or x.age>0):continue
  for f in ('id','owner','tankType','bounces','bounceLimit'):disc('bullet_'+f,getattr(x,f),getattr(y,f))
  near('bullet_x',W-x.x,y.x,TOL_POS);near('bullet_y',x.y,y.y,TOL_POS);near('bullet_vx',x.vx,-y.vx,TOL_POS);near('bullet_vy',x.vy,y.vy,TOL_POS)
  for f in ('age','r'):near('bullet_'+f,getattr(x,f),getattr(y,f))
def frames(oa,ob,acts,macts,err):
 # Compare original untouched C one-frame executions to the canonical
 # four-frame NativeArena advance on each side of the reflection.
 a,b=oa.clone(),ob.clone();S,T=a.match.S,b.match.S
 for i,(act,mact) in enumerate(zip(acts,macts)):
  x=action(act);y=action(mact);require('tankType' not in x and 'tankType' not in y,'R75 fixed scout')
  S.tanks[i].mv,S.tanks[i].tn,S.tanks[i].fire=x['move'],x['turn'],int(x['fire'])
  T.tanks[i].mv,T.tanks[i].tn,T.tanks[i].fire=y['move'],y['turn'],int(y['fire'])
 n=0;cmp(a,b,err)
 for _ in range(4):
  if a.terminal or b.terminal:require(a.terminal and b.terminal,'asymmetric termination inside decision');break
  load()._LIB.step_n_frames(C.byref(S),1);load()._LIB.step_n_frames(C.byref(T),1);cmp(a,b,err);n+=1
 return a,b,n
def validate_game(root,row,mirror,f,oracle,dll,out,*,target_handler=None):
 p=root/f"full-{row['index']}-{f['seat']}-{f['mode']}";require(sha(p/'actual-search.npz')==f['labels_sha'] and sha(p/'trace.json.gz')==f['trace_sha'],'frozen data')
 with np.load(p/'actual-search.npz',allow_pickle=False) as z:x={k:z[k].copy() for k in z.files}
 t=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()));a,b=initial(row),initial(mirror);err={};cmp(a,b,err);count=0;decisions=[];obs=[];events=[]
 for tick in range(0,60,4):
  require(a.tick==b.tick==tick,'fixed prep')
  aa,bb,n=frames(a,b,[{},{}],[{},{}],err);ea=oracle.step(a,[{},{}]);eb=oracle.step(b,[{},{}]);require(not ea and not eb and aa.native_state_bytes()==a.native_state_bytes() and bb.native_state_bytes()==b.native_state_bytes(),'exact prep frame parity');count+=n
 require(native(a)==row['initial_sha'],'original root')
 seat=f['seat'];require(len(t['actual'])==len(x['seat'])==f['td_rows'],'all data')
 for i,q in enumerate(t['actual']):
  require(a.tick==b.tick==q['tick']==x['tick'][i] and native(a)==t['search'][i]['root_sha'],'root identity')
  en=encode(a,seat);mn=encode(b,seat);require(all(np.array_equal(x[k][i],v) for k,v in zip(('spatial','global_input','legal','cell','prep'),en)),'actual original feature')
  require(np.array_equal(en[2][PERM],mn[2]),f"tick {a.tick} hero V3 mask reflection mismatch: {np.flatnonzero(en[2][PERM]^mn[2]).tolist()}")
  # Both public policies are evaluated only for legality symmetry; the
  # recorded dynamic rival's actual continuous action need not obey V3.
  peer=encode(a,1-seat);mp=encode(b,1-seat)
  require(np.array_equal(peer[2][PERM],mp[2]),f"tick {a.tick} rival V3 mask reflection mismatch")
  acts=q['actual_joint'];macts=[mirror_action(v) for v in acts];require(acts[seat]==ACTIONS[x['chosen'][i]] and macts[seat]==ACTIONS[PERM[x['chosen'][i]]] and mn[2][PERM[x['chosen'][i]]],'chosen reflection legal')
  aa,bb,n=frames(a,b,acts,macts,err);ea=oracle.step(a,acts);eb=oracle.step(b,macts)
  require(ea==eb==q['events'] and aa.native_state_bytes()==a.native_state_bytes() and bb.native_state_bytes()==b.native_state_bytes() and native(a)==q['after_state_sha'],'event and exact 4-frame parity')
  count+=n;obs.append(mn);events.extend(eb);decisions.append(dict(tick=q['tick'],acts=macts,after_sha=native(b),events=eb))
 require(a.terminal and b.terminal and native(a)==read(p/'report.json')['end_sha'],'natural terminal')
 pts,_=a.scores();mpts,_=b.scores();require([pts[i] for i in (0,1)]==[mpts[i] for i in (0,1)]==f['points'],'score equality')
 # Action-index permutation is involutive: target prior/real visit count,
 # raw Q/moments and processed policy target all permuted, seat/TD unchanged.
 y={k:v.copy() for k,v in x.items()}
 for key in ('search_visits','search_q_wl','target_weights','target_utilities','target_priors','target_int16','target_normalized','target_weight_sq','target_utility_sq'):y[key]=x[key][:,PERM].copy()
 y['chosen']=PERM[x['chosen']]
 for k,vals in zip(('spatial','global_input','legal','cell','prep'),zip(*obs)):y[k]=np.stack(vals)
 for name in ('root_wl','root_nr','td','terminal_points','target_scales','seat','tick'):require(np.array_equal(x[name],y[name]),'invariant target')
 y.update(schema=CONDITIONAL_SCHEMA,source=CONDITIONAL_SOURCE,hero_seat=seat,conditional_mode=f['mode'],corpus_receipt_sha=INDEP,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic')
 if target_handler is None:validate_targets(y)
 else:y=target_handler(x,y)
 wl=(np.clip(y['root_wl'],-1,1)+1)/2;vv=np.column_stack((wl,1-wl,np.zeros_like(wl)));p0=mpts[seat]/100;vv=np.vstack((vv,[p0,1-p0,0.]));td=np.stack([[mixture(dll,vv,j,h) for h in factors(361)] for j in range(len(wl))]);require(np.array_equal(td,y['td']),'original TD invariant exact')
 pref=f"{row['index']}-{seat}-{f['mode']}";np.savez_compressed(out/(pref+'.npz'),**y);dump(out/(pref+'-tape.json'),dict(map=mirror['map_sha'],source_map=row['map_sha'],seat=seat,mode=f['mode'],prep='15 neutral decisions',decisions=decisions,terminal=native(b),points=f['points']))
 return dict(key=pref,map=mirror['map_sha'],source_map=row['map_sha'],frames=count,rows=len(obs),max_abs_errors=err,events=len(events),outcome=f['points'][seat],source_label_sha=f['labels_sha'],mirror_label_sha=sha(out/(pref+'.npz')),mirror_tape_sha=sha(out/(pref+'-tape.json')),all_legal_permutation=True,all_targets_recompute=True)
def main(w,out):
 out.mkdir(exist_ok=False);root=w/'r75-guide';reg=read(root/'registration.json');full=read(root/'full-report.json');require([sha(root/k) for k in ('registration.json','full-report.json','full-independent.json','win-owner-replay.json')]==[REG,FULL,INDEP,OWN] and FEATURE_SCHEMA=='katatank-public-subcell-v2' and len(full['rows'])==16,'fixed source')
 mm=[mirror_map(r) for r in reg['maps']];dump(out/'reflected-maps.json',mm)
 dump(out/'registration.json',dict(source=identity(),prior_report_sha=FULL,prior_independent_sha=INDEP,profiles=FEATURE_SCHEMA,tolerances=dict(position_velocity=TOL_POS,angular=TOL_ANGLE,other=TOL_OTHER),symmetry='x→W-x, angle→π-angle, action turn sign negated; preserve seats/move/fire/type/seed; wall endpoints swapped in same wall order; outline order reversed; node position reflected; root features regenerate from C, policy action permutation exact',frame_scope='check every single original C physics frame and every decision; discrete HP, eliminations, cooldown, projectile identity/owner/bounce/hit, RNG tie seat, pickup and terminal exact. Position/velocity absolute <=1e-8, angle modulo error<=1e-10; not general proof given degenerate exact-overlap fallback/polygon edges; no use if ANY of16 games fails.',action_perm=PERM.tolist(),map_file_sha=sha(out/'reflected-maps.json'),expected_games=16,expected_rows=238))
 facts=[];fail=[]
 with tempfile.TemporaryDirectory() as tmp:
  d=Path(tmp);oracle=Oracle(d);dll=build_td(d/'td')
  for f in full['rows']:
   r=next(x for x in reg['maps'] if x['map_sha']==f['map']);key=[r['index'],f['seat'],f['mode']]
   try:z=validate_game(root,r,mm[r['index']],f,oracle,dll,out);facts.append(z);print('REFLECT_OK',key,z['frames'],z['rows'],flush=True)
   except (ValueError,AssertionError) as ex:fail.append(dict(key=key,reason=str(ex)));print('REFLECT_REJECT',key,str(ex),flush=True)
  ok=len(facts)==16 and not fail and sum(x['rows'] for x in facts)==238
  dump(out/'report.json',dict(source=identity(),registration_sha=sha(out/'registration.json'),all_games_pass=ok,successes=facts,failures=fail,eligible_for_training=ok,rows=sum(x['rows'] for x in facts),frames=sum(x['frames'] for x in facts),scope='Observed replay equivalence only, no new game strength or new search. If any failed row, no augmentation training permitted.'))
 print('REFLECT_RESULT',ok,len(facts),len(fail),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();main(a.workspace,a.out)
