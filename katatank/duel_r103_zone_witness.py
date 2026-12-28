"""Finite path witness on historical initial geometry with an independent
stationary opponent from the root, not any recorded future reply or label.
Not a deployed policy or guarantee against moving opponents."""
import argparse,collections,gzip,heapq,json,math,time
from pathlib import Path
from katatank.duel_r102_zone_loss import PINS,H,read,zs,margin,frames,NON
from katatank.native_arena import NativeArena
from katatank.duel_frontload_course import native
from katatank.duel_provenance import identity
from katatank.duel_safe_fire import point_segment
from katatank.duel_forward_cert import clipdist
from katatank.nn_features import ACTIONS
from katatank.duel_r71_isolated_lineage import dump
EPS=1e-7;TR=16.;STEP=48.;MAX=150;T0=3900;TARGET_TICK=4740
def route_grid(a):
 S=a.match.S;o,c=a.observation(0);mp=o['map'];me=o['self'];enemy=next(q for q in o['players'] if q['id']!=me['id'])
 start=(me['x'],me['y']);e=(enemy['x'],enemy['y'])
 walls=[tuple(float(w[k]) for k in ('x1','y1','x2','y2')) for w in mp['walls']]
 def clear(p):return min(point_segment(*p,*w) for w in walls)
 def vis(p,q,minclear):return all(clipdist(p,q,*w)>=minclear-EPS for w in walls)
 def inside(p):
  # Original public polygon, require inside original unshrunk arena.
  return margin(S,*p,0)>TR
 nodes={}
 nx=math.ceil(mp['width']/STEP);ny=math.ceil(mp['height']/STEP)
 for i in range(1,nx):
  for j in range(1,ny):
   p=(float(i*STEP),float(j*STEP))
   if inside(p) and clear(p)>=TR+2. and math.dist(p,e)>=TR*2+5:nodes[i,j]=p
 goals={k for k,p in nodes.items() if margin(S,*p,TARGET_TICK)>=48. and math.dist(p,e)>=80.}
 # Future target zone positive and independent stationary other clearance.
 assert goals
 ss='start';dist={ss:0.};prev={};heap=[(0.,0,ss)];serial=0;end=None
 while heap:
  d,_,k=heapq.heappop(heap)
  if d!=dist[k]:continue
  if k in goals:end=k;break
  p=start if k==ss else nodes[k]
  if k==ss:cands=[j for j,q in nodes.items() if math.dist(q,p)<=STEP*3 and vis(p,q,TR)]
  else:cands=[(k[0]+i,k[1]+j) for i,j in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)) if (k[0]+i,k[1]+j) in nodes and vis(p,nodes[k[0]+i,k[1]+j],TR+2.)]
  for v in cands:
   q=nodes[v];nd=d+math.dist(q,p)
   if nd<dist.get(v,math.inf):dist[v]=nd;prev[v]=k;serial+=1;heapq.heappush(heap,(nd,serial,v))
 if end is None:return dict(found=False,nodes=len(nodes),goals=len(goals),visited=len(dist))
 result=[];k=end
 while k!=ss:result.append(nodes[k]);k=prev[k]
 result.reverse();# Smooth only verified actual straight connections.
 path=[];p=start
 while result:
  i=max(j for j,q in enumerate(result) if vis(p,q,TR if p==start else TR+2.))
  p=result[i];path.append(p);result=result[i+1:]
 return dict(found=True,nodes=len(nodes),goals=len(goals),visited=len(dist),path=path,start=start,enemy=e,original_length=dist[end],smoothed_length=sum(math.dist(p,q) for p,q in zip([start]+path,path)),target_margin=margin(S,*path[-1],TARGET_TICK),min_segment_clear=min(min(clipdist(p,q,*w) for w in walls) for p,q in zip([start]+path,path)))
def main(w,out):
 out.mkdir(exist_ok=False);assert not identity()['dirty']
 for p,h in PINS.items():assert H(w/p)==h
 m=read(w/'private-fixtures/extra-dev-maps.json')[4];tf=w/'r89-teacher-baby/4-0.json.gz';data=json.loads(gzip.decompress(tf.read_bytes()));old=next(r for r in data['roots'] if r['tick']==T0)
 a=NativeArena(m['map'],m['spawns'],['scout','scout'],seed=int(m['seed'][:12],16))
 # Past only. From exact root replace opponent by own neutral response; do not
 # read any future actual action to choose any candidate.
 for q in data['trace']:
  if q['tick']>=T0:break
  a.advance(q['actual_joint']);assert native(a)==q['after_sha']
 assert native(a)==old['root_sha'] and a.tick==T0 and all(t.hp==3 for t in a.match.S.tanks[:2])
 geo=route_grid(a);assert geo['found'],'no finite grid witness'
 origin=native(a);start=a.clone();path=list(geo['path']);trans=[];fr=[];injury=0;minsep=math.inf
 def xy(z):t=z.match.S.tanks[0];return (t.x,t.y)
 target=path[-1]
 for _ in range(MAX):
  if not path or a.terminal:break
  while len(path)>1 and math.dist(xy(a),path[0])<=8:path.pop(0)
  p=path[0]
  if len(path)==1 and math.dist(xy(a),p)<=8:break
  startns=time.perf_counter_ns();choices=[]
  for i in NON:
   b=a.clone();b.advance([ACTIONS[i],{}]);S=b.match.S;t=S.tanks[0];d=math.dist((t.x,t.y),p);ang=math.atan2(p[1]-t.y,p[0]-t.x);err=min(abs(math.remainder(ang-t.angle,math.tau)),abs(math.remainder(ang-t.angle-math.pi,math.tau)))
   # Exact one decision geometry, tie rule prefers heading alignment or
   # stationarity rather than pushing into wall; not a combat policy.
   score=(int(t.hp),-(d+8.*err),-d,-abs(ACTIONS[i]['move']),-i)
   choices.append((score,i,b))
  _,i,b=max(choices,key=lambda x:x[0]);ts=(time.perf_counter_ns()-startns)/1e6
  z,rows=frames(a,[ACTIONS[i],{}]);assert native(z)==native(b)
  trans.append(dict(tick=a.tick,root=native(a),chosen=i,waypoint=p,after=native(z),actual_xy=xy(z),ms=ts,all_scores=[(i,list(score)) for score,i,_ in choices]))
  fr.extend(rows);injury+=sum(q['storm_damage'][0] for q in rows);minsep=min(minsep,min(math.dist(*q['xy']) for q in rows));a=z
 # Strict C witness supports safe arrival before original first injury only
 # under independent fixed neutral rival, not arbitrary future behavior.
 arrival=dict(tick=a.tick,xy=xy(a),margin_now=margin(a.match.S,*xy(a),a.tick),margin_target_tick=margin(a.match.S,*xy(a),TARGET_TICK),hp=int(a.match.S.tanks[0].hp),distance_to_target=math.dist(xy(a),target))
 passed=arrival['distance_to_target']<=8 and arrival['tick']<4499 and arrival['hp']==3 and arrival['margin_target_tick']>0 and injury==0 and minsep>32
 # From reached pose, hold both stationary to originally damaged tick+240;
 # verify same physical safe zone under the independent neutral response.
 hold=start.clone();hold=a
 held=[]
 if passed:
  while hold.tick<TARGET_TICK and not hold.terminal:
   hold,rr=frames(hold,[{},{}]);held.extend(rr)
  passed=hold.tick>=TARGET_TICK and hold.match.S.tanks[0].hp==3 and int(hold.match.S.stormHits[0])==0
 dump(out/'registration.json',dict(source=identity(),root_tick=T0,root_sha=origin,trace_sha=H(tf),max_decisions=MAX,target_tick=TARGET_TICK,graph_grid_step=STEP,scope='Historical past-only exact original root, fixed own neutral rival thereafter, no original opponent future replies or actions as labels. Finite geometric path and real C hold witness only.'))
 dump(out/'trace.json',trans);dump(out/'motion-frames.json',fr);dump(out/'hold-frames.json',held)
 dump(out/'report.json',dict(source=identity(),registration_sha=H(out/'registration.json'),graph=geo,arrival=arrival,passed=passed,own_decisions=len(trans),own_max_ms=max(x['ms'] for x in trans),own_storm_injury=injury,minimum_center_sep=minsep,hold_frames=len(held),hold_end=int(hold.tick),hold_hp=int(hold.match.S.tanks[0].hp),file_sha={k:H(out/k) for k in ('trace.json','motion-frames.json','hold-frames.json')},scope='Existence of early escape in one neutral original-C response continuation only. No universal opponent safety, no actual standard win, no training or official use.'))
 print('R103_WITNESS',geo,arrival,passed,len(trans),len(held),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
