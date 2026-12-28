"""Historical original-C zone loss diagnosis, no opponent executable/labels."""
import argparse,ctypes as C,collections,gzip,hashlib,json,math
from pathlib import Path
from katatank.native_arena import NativeArena,action
from katatank.referee_build import load
from katatank.duel_frontload_course import native
from katatank.duel_provenance import identity,setup_id
from katatank.duel_r71_isolated_lineage import dump
from katatank.nn_features import ACTIONS
PINS={'r89-teacher-baby/registration.json':'fa1bc8cb16218b5b14611037aa97977b0fa539e7bbbbe03ce603f665a2e25dec','r89-teacher-baby/4-0.json.gz':'9394020e0bbd83342c95704c38731cb624432f3f8909169c44f69a2cec4deaf5','private-fixtures/extra-dev-maps.json':'707c71e590fac502dae5d45837f9b615f90d01c82f5fe36eb3101cf6b481e1dd'}
NON=[i for i,a in enumerate(ACTIONS) if 'move' in a and not a['fire']]
def H(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def zs(S,k):
 t=float(k)/60.
 if t<=S.stormStart:return 1.
 if t<=S.holdS:return 1.+(S.holdScale-1.)*((t-S.stormStart)/(S.holdS-S.stormStart))
 if t<=S.holdE:return S.holdScale
 if t<S.stormEnd:return S.holdScale+(S.finalScale-S.holdScale)*((t-S.holdE)/(S.stormEnd-S.holdE))
 return S.finalScale
def margin(S,x,y,k):
 s=zs(S,k)
 if s<=0:return -1.
 return min((x-(S.cx+(e.ax-S.cx)*s))*e.nx+(y-(S.cy+(e.ay-S.cy)*s))*e.ny for e in S.zedges[:S.nOutline])
def static_exit(S,k,seat):
 t=S.tanks[seat]
 if zs(S,k)<=0 or margin(S,t.x,t.y,k)<-1e-9:return k
 if zs(S,S.maxTick)>0 and margin(S,t.x,t.y,S.maxTick)>=-1e-9:return None
 l=k+1;r=S.maxTick
 while l<r:
  m=(l+r)//2
  if zs(S,m)<=0 or margin(S,t.x,t.y,m)<-1e-9:r=m
  else:l=m+1
 return l
def frames(a,acts):
 # Battle-only original exact controls; no prep/type change.
 assert a.tick>=60
 z=a.clone();S=z.match.S
 for i,raw in enumerate(acts):
  q=action(raw);assert 'tankType' not in q;t=S.tanks[i];t.mv=q['move'];t.tn=q['turn'];t.fire=int(q['fire'])
 rows=[]
 for _ in range(4):
  if z.terminal:break
  old=[int(S.stormHits[i]) for i in (0,1)];oldout=[int(S.tanks[i].outTicks) for i in (0,1)]
  was=[bool(S.tanks[i].alive) for i in (0,1)];oldhp=[int(S.tanks[i].hp) for i in (0,1)]
  load()._LIB.step_one_frame(C.byref(S))
  m=[margin(S,t.x,t.y,S.tick) for t in S.tanks[:2]];out=[int(S.tanks[i].outTicks) for i in (0,1)];injury=[int(S.stormHits[i])-old[i] for i in (0,1)]
  exp=[(oldout[i]+1 if zs(S,S.tick)<=0 or m[i]<-1e-9 else 0) if was[i] and S.tick/60.>=S.stormStart else oldout[i] for i in (0,1)]
  assert out==exp
  exinj=[int(was[i] and S.tick/60.>=S.stormStart and exp[i]>0 and (exp[i]-1)%60==0) for i in (0,1)];assert injury==exinj
  assert [oldhp[i]-int(S.tanks[i].hp) for i in (0,1)]==injury  # this actual no-shot game, no pickups HP/kill
  rows.append(dict(tick=int(S.tick),margin=m,out_ticks=out,hp=[int(S.tanks[i].hp) for i in (0,1)],xy=[[float(S.tanks[i].x),float(S.tanks[i].y)] for i in (0,1)],scale=zs(S,S.tick),storm_damage=injury,state_sha=native(z)))
 return z,rows
def main(w,out):
 out.mkdir(exist_ok=False);assert not identity()['dirty']
 for p,s in PINS.items():assert H(w/p)==s
 rep=read(w/'r89-teacher-baby/4-0.json');tf=w/'r89-teacher-baby/4-0.json.gz';assert rep['trace_sha']==H(tf) and rep['points']==[0,100] and rep['own_over100']==1140 and rep['opponent']['native'] and rep['zero_fallback_verified']
 m=read(w/'private-fixtures/extra-dev-maps.json')[4];reg=read(w/'r89-teacher-baby/registration.json');assert [rep['map'],0,rep['seed'],rep['setup_sha']] in reg['keys'] and setup_id(m)==rep['setup_sha']
 data=json.loads(gzip.decompress(tf.read_bytes()));assert len(data['trace'])==1155 and all(not q['events'] and q['emitted']==[0,0] for q in data['trace'])
 a=NativeArena(m['map'],m['spawns'],['scout','scout'],seed=int(m['seed'][:12],16));assert native(a)==rep['initial_sha']
 roots={q['tick']:q for q in data['roots']};allframes=[];rootrows=[];shrink_candidates=[];counts=collections.Counter()
 # Frozen interval includes four seconds before recorded first injury decision,
 # through actual terminal. Counterfactual uses recorded exact opponent action
 # for retrospective comparison AND all fifteen discrete no-new-fire replies.
 # No observed action is ever a training target or deployed action.
 start=rep['first_damage'][0]-240
 for q in data['trace']:
  tick=q['tick'];assert a.tick==tick
  if tick<60:a.advance(q['actual_joint']);assert native(a)==q['after_sha'];continue
  assert native(a)==roots[tick]['root_sha'] and roots[tick]['legal_fire_ids']==[] and ACTIONS[roots[tick]['chosen']]==q['actual_joint'][0]
  S=a.match.S;oldmargin=margin(S,S.tanks[0].x,S.tanks[0].y,tick);deadline=static_exit(S,tick,0)
  z,fr=frames(a,q['actual_joint']);assert native(z)==q['after_sha'];allframes.extend(fr);actual_end=fr[-1]['margin'][0]
  rr=dict(tick=tick,old_margin=oldmargin,actual_end_margin=actual_end,static_exit_tick=deadline,static_exit_in=None if deadline is None else deadline-tick,actual_hp_end=fr[-1]['hp'][0],old_hp=int(S.tanks[0].hp),chosen=roots[tick]['chosen'],hint=roots[tick]['hint'],own_xy=[float(S.tanks[0].x),float(S.tanks[0].y)],other_xy=[float(S.tanks[1].x),float(S.tanks[1].y)])
  rootrows.append(rr)
  if tick>=start:
   branches=[];better=[]
   for i in NON:
    c=a.clone();c.advance([ACTIONS[i],q['actual_joint'][1]]);t=c.match.S.tanks[0];vf=margin(c.match.S,t.x,t.y,c.tick);hp=int(t.hp)
    opts=[]
    for j in NON:
      u=a.clone();u.advance([ACTIONS[i],ACTIONS[j]]);t2=u.match.S.tanks[0];opts.append((margin(u.match.S,t2.x,t2.y,u.tick),int(t2.hp),int(u.tick)))
    b=dict(action=i,actual_reply_end=[vf,hp,c.tick],sampled_min_margin=min(y[0] for y in opts),sampled_min_hp=min(y[1] for y in opts),sampled_ends=opts)
    branches.append(b);counts['actual_branches']+=1;counts['sampled_branches']+=len(opts)
    if hp>=rr['actual_hp_end'] and vf>actual_end+1e-7:better.append(b)
   best=max(branches,key=lambda y:(y['sampled_min_hp'],y['sampled_min_margin'],-y['action']));counts['roots']+=1;counts['exist_actual_better']+=bool(better)
   counts['exist_all_sample_better']+=any(y['sampled_min_hp']>=rr['actual_hp_end'] and y['sampled_min_margin']>actual_end+1e-7 for y in branches)
   counts['exist_all_sample_better_gt1']+=any(y['sampled_min_hp']>=rr['actual_hp_end'] and y['sampled_min_margin']>actual_end+1. for y in branches)
   counts['all_sample_better_avoids_hp_loss']+=any(y['sampled_min_hp']>rr['actual_hp_end'] for y in branches)
   shrink_candidates.append(dict(**rr,actual_joint_own=q['actual_joint'][0],branches=branches,best_sampled=best['action'],best_sampled_margin=best['sampled_min_margin'],best_sampled_hp=best['sampled_min_hp']))
  a=z
 assert a.terminal and native(a)==rep['terminal_sha'] and a.tick==rep['end_tick'] and list(a.match.S.stormHits[:2])==[3,0]
 hurt=[f for f in allframes if f['storm_damage'][0]]
 assert len(hurt)==3 and len(rootrows)==1140
 def putgzip(p,x):
  with gzip.open(p,'wt',encoding='utf8',compresslevel=6) as g:json.dump(x,g,separators=(',',':'))
 putgzip(out/'frames.json.gz',allframes);putgzip(out/'roots.json.gz',rootrows);putgzip(out/'conditional.json.gz',shrink_candidates)
 dump(out/'registration.json',dict(source=identity(),report_sha=H(w/'r89-teacher-baby/4-0.json'),trace_sha=H(tf),maps_sha=PINS['private-fixtures/extra-dev-maps.json'],old_first_injury_decision=rep['first_damage'][0],conditional_start=start,source_scope='Historical terminal 4-0 only; all actual battle frames, fixed four-second lead window + all subsequent roots, fifteen own and fifteen separate no-new-fire reply commands. No teacher labels, no new native opponent calls and no strategy changes.'))
 warning_counts={f'lead_{q}_frames':sum(r['static_exit_in'] is not None and 0<r['static_exit_in']<=q for r in rootrows if r['tick']<hurt[0]['tick']) for q in (4,60,120,240,600)}
 dump(out/'report.json',dict(source=identity(),registration_sha=H(out/'registration.json'),terminal_sha=native(a),actual_battle_frames=len(allframes),actual_roots=len(rootrows),first_damage_physical=hurt[0]['tick'],hurt=hurt,storm_hits=[int(a.match.S.stormHits[i]) for i in (0,1)],zero_shots=True,zero_fire_windows=True,actual_terminal=a.tick,strict_valid=False,conditional=dict(counts),static_warning_counts=warning_counts,first_hurt_root=next(r for r in shrink_candidates if r['tick']==rep['first_damage'][0]),last_root={k:v for k,v in shrink_candidates[-1].items() if k!='branches'},artifact_sha={x:H(out/x) for x in ('frames.json.gz','roots.json.gz','conditional.json.gz')},scope='Exact original C full historical zone/no shots damage replay; finite four-frame retrospective actual reply and 15x15 no-new-fire samples, no universal safety/longer-horizon response guarantee, no new wins.'))
 print('R102_ZONE',[(x['tick'],x['margin'][0],x['out_ticks'][0],x['hp'][0]) for x in hurt],dict(counts),warning_counts,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
