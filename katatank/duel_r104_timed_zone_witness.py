"""Time-constrained finite grid paths in actual archived game roots with
fixed own neutral opponent thereafter. No real opponent future or training.
Conservative scheduled edge clearance is a filter, actual original C is the
acceptance witness. Not a universal bound on arbitrary future movement."""
import argparse,heapq,json,gzip,math,time
from pathlib import Path
from katatank.duel_r102_zone_loss import PINS,H,read,zs,margin,frames,NON
from katatank.duel_r103_zone_witness import STEP,TR,EPS
from katatank.native_arena import NativeArena
from katatank.duel_frontload_course import native
from katatank.duel_provenance import identity
from katatank.duel_safe_fire import point_segment
from katatank.duel_forward_cert import clipdist
from katatank.nn_features import ACTIONS
from katatank.duel_r71_isolated_lineage import dump
ROOTS=(3600,3900,4200,4352);TARGET_TICK=4740;DEADLINE=4499;TURN_GUARD=32;MARGIN_BUFFER=8.
def route(a):
 S=a.match.S;o,_=a.observation(0);mp=o['map'];me=o['self'];e=next(t for t in o['players'] if t['id']!=me['id']);start=(me['x'],me['y']);ep=(e['x'],e['y'])
 ws=[tuple(float(w[k]) for k in ('x1','y1','x2','y2')) for w in mp['walls']]
 def clear(p):return min(point_segment(*p,*w) for w in ws)
 def vis(p,q,m):return all(clipdist(p,q,*w)>=m-EPS for w in ws)
 speed=me['moveSpeed']/60.
 nodes={}
 for i in range(1,math.ceil(mp['width']/STEP)):
  for j in range(1,math.ceil(mp['height']/STEP)):
   p=(float(i*STEP),float(j*STEP))
   if margin(S,*p,a.tick)>MARGIN_BUFFER and clear(p)>=TR+2 and math.dist(p,ep)>=2*TR+5:nodes[i,j]=p
 goals={k for k,p in nodes.items() if margin(S,*p,TARGET_TICK)>=48 and math.dist(p,ep)>=80}
 d={'start':0};prev={};heap=[(0,0,'start')];serial=0;end=None
 while heap:
  t,_,k=heapq.heappop(heap)
  if t!=d[k]:continue
  if k in goals:end=k;break
  p=start if k=='start' else nodes[k]
  if k=='start':links=[j for j,q in nodes.items() if math.dist(p,q)<=STEP*3 and vis(p,q,TR)]
  else:links=[(k[0]+i,k[1]+j) for i,j in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)) if (k[0]+i,k[1]+j) in nodes and vis(p,nodes[k[0]+i,k[1]+j],TR+2.)]
  for v in links:
   q=nodes[v];dt=math.ceil(math.dist(p,q)/speed)+TURN_GUARD;nd=t+dt;y=a.tick+nd
   # Zone is convex and monotonically shrinking: both edge endpoints at
   # latest nominal end time checked. Does not prove actual controller tracks
   # this straight segment or fixed elapsed bound; actual C verifies witness.
   if y>=DEADLINE or min(margin(S,*p,y),margin(S,*q,y))<MARGIN_BUFFER:continue
   if nd<d.get(v,math.inf):d[v]=nd;prev[v]=k;serial+=1;heapq.heappush(heap,(nd,serial,v))
 if end is None:return dict(found=False,nodes=len(nodes),goals=len(goals),visited=len(d),path=[],nominal_time=None)
 path=[];k=end
 while k!='start':path.append(dict(xy=nodes[k],nominal_tick=a.tick+d[k],nominal_margin=margin(S,*nodes[k],a.tick+d[k])));k=prev[k]
 path.reverse()
 # Time-constrained smoothing does not exceed verified previous scheduled
 # time. Use exact same time formula for each new visible segment.
 smooth=[];p=start;elapsed=0
 while path:
  choices=[]
  for i,q in enumerate(path):
   qx=tuple(q['xy']);nd=elapsed+math.ceil(math.dist(p,qx)/speed)+TURN_GUARD;at=a.tick+nd
   if at<=q['nominal_tick'] and min(margin(S,*p,at),margin(S,*qx,at))>=MARGIN_BUFFER and vis(p,qx,TR if p==start else TR+2.):choices.append((i,nd,qx))
  if not choices:return dict(found=False,nodes=len(nodes),goals=len(goals),visited=len(d),path=[],nominal_time=None,reason='constrained smoothing unavailable')
  i,elapsed,p=choices[-1];smooth.append(dict(xy=p,nominal_tick=a.tick+elapsed,nominal_margin=margin(S,*p,a.tick+elapsed)));path=path[i+1:]
 return dict(found=True,nodes=len(nodes),goals=len(goals),visited=len(d),path=smooth,nominal_time=elapsed,target_margin=margin(S,*smooth[-1]['xy'],TARGET_TICK))
def control(a,r):
 path=[tuple(q['xy']) for q in r['path']];target=path[-1];trans=[];fr=[];sep=math.inf
 def xy(z):t=z.match.S.tanks[0];return (t.x,t.y)
 while a.tick<DEADLINE-4 and not a.terminal:
  while len(path)>1 and math.dist(xy(a),path[0])<=8:path.pop(0)
  p=path[0]
  if len(path)==1 and math.dist(xy(a),p)<=8:break
  start=time.perf_counter_ns();options=[]
  for i in NON:
   b=a.clone();b.advance([ACTIONS[i],{}]);S=b.match.S;t=S.tanks[0]
   dist=math.dist((t.x,t.y),p);ang=math.atan2(p[1]-t.y,p[0]-t.x);err=min(abs(math.remainder(ang-t.angle,math.tau)),abs(math.remainder(ang-t.angle-math.pi,math.tau)))
   score=(int(t.hp),-(dist+8*err),-dist,-abs(ACTIONS[i]['move']),-i)
   options.append((score,i,b))
  _,i,b=max(options,key=lambda q:q[0]);ms=(time.perf_counter_ns()-start)/1e6
  z,rr=frames(a,[ACTIONS[i],{}]);assert native(z)==native(b);sep=min(sep,min(math.dist(*q['xy']) for q in rr));fr.extend(rr)
  trans.append(dict(tick=a.tick,root=native(a),waypoint=p,chosen=i,after=native(z),xy=xy(z),ms=ms));a=z
 arrive=dict(tick=a.tick,xy=xy(a),distance=math.dist(xy(a),target),hp=int(a.match.S.tanks[0].hp),margin_future=margin(a.match.S,*xy(a),TARGET_TICK),storm=int(a.match.S.stormHits[0]))
 passed=arrive['distance']<=8 and arrive['tick']<DEADLINE and arrive['hp']==3 and arrive['storm']==0 and arrive['margin_future']>0 and sep>32
 held=[]
 if passed:
  while a.tick<TARGET_TICK and not a.terminal:
   a,rr=frames(a,[{},{}]);held.extend(rr)
  passed=a.tick>=TARGET_TICK and a.match.S.tanks[0].hp==3 and int(a.match.S.stormHits[0])==0
 return dict(passed=passed,arrival=arrive,decisions=len(trans),peak_ms=max((q['ms'] for q in trans),default=0.),minimum_sep=sep if math.isfinite(sep) else None,hold_tick=a.tick,hold_hp=int(a.match.S.tanks[0].hp),hold_frames=len(held)),trans,fr,held
def main(w,out):
 out.mkdir(exist_ok=False);assert not identity()['dirty']
 for p,h in PINS.items():assert H(w/p)==h
 m=read(w/'private-fixtures/extra-dev-maps.json')[4];tf=w/'r89-teacher-baby/4-0.json.gz';data=json.loads(gzip.decompress(tf.read_bytes()));old={r['tick']:r for r in data['roots']}
 a=NativeArena(m['map'],m['spawns'],['scout','scout'],seed=int(m['seed'][:12],16));past={}
 for q in data['trace']:
  if q['tick'] in ROOTS:assert native(a)==old[a.tick]['root_sha'];past[a.tick]=a.clone()
  if q['tick']==ROOTS[-1]:break
  a.advance(q['actual_joint']);assert native(a)==q['after_sha']
 assert set(past)==set(ROOTS)
 dump(out/'registration.json',dict(source=identity(),root_ticks=list(ROOTS),root_sha=[native(past[t]) for t in ROOTS],trace_sha=H(tf),deadline=DEADLINE,target_tick=TARGET_TICK,step=STEP,turn_guard=TURN_GUARD,margin_buffer=MARGIN_BUFFER,negative_prior_report=H(w/'r103-zone-witness/report.json'),scope='Fixed historical roots, past-only replay to each, independent self neutral opponent thereafter. Time constraint on candidate sampled path plus actual original C witness; no full opponent safety or learning.'))
 facts=[]
 for t in ROOTS:
  z=past[t].clone();g=route(z);x=dict(root_tick=t,graph=g,passed=False)
  if g['found']:
   r,trans,fr,held=control(z,g);x.update(r)
   files={f'{t}-trace.json':trans,f'{t}-frames.json':fr,f'{t}-hold.json':held}
   for name,v in files.items():dump(out/name,v)
   x['files']={name:H(out/name) for name in files}
  facts.append(x);print('R104_ROOT',t,g['found'],x['passed'],x.get('arrival'),flush=True)
 dump(out/'report.json',dict(source=identity(),registration_sha=H(out/'registration.json'),attempts=len(facts),passed=sum(x['passed'] for x in facts),facts=facts,scope='No new true-opponent evaluation. Finite existence under neutral independent opponent response only, no guarantee or trained policy; failed roots always retained.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
