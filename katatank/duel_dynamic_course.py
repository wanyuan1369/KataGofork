"""Original isolated dynamic virtual-game course. Public two-decision
movement lookahead, actual short certificate at each fire. Enemy is our
independently scripted active rival; never learn enemy actions as labels.
No development or old curriculum geometry reads. No network submission.
"""
import argparse,hashlib,json,math,tempfile,collections
from pathlib import Path
from katatank.native_arena import NativeArena
from katatank.duel_provenance import identity
from katatank.duel_forward_cert import certifier,point_segment
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.nn_features import ACTIONS
BATTLE=ACTIONS[7:]
MOVES=[k for k in range(7,len(ACTIONS)) if not ACTIONS[k]['fire']]
FIRE=[k for k in range(7,len(ACTIONS)) if ACTIONS[k]['fire']]
def sha(b):return hashlib.sha256(b).hexdigest()
def nsha(a):r,c=a.native_state_bytes();return sha(r+bytes(c))
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def maphash(m):return sha(json.dumps(m,sort_keys=True,separators=(',',':')).encode())
def create(index):
    # Original procedural training-only layouts: borders and two unique off-
    # centre obstacles. Central combat area remains open. Deterministic new ID.
    w,h=1728,1152;cx,cy=w/2,h/2
    outline=[dict(x=x,y=y) for x,y in ((0,0),(w,0),(w,h),(0,h))]
    walls=[dict(x1=0,y1=0,x2=w,y2=0,border=True),dict(x1=w,y1=0,x2=w,y2=h,border=True),dict(x1=w,y1=h,x2=0,y2=h,border=True),dict(x1=0,y1=h,x2=0,y2=0,border=True),dict(x1=250+16*index,y1=180,x2=250+16*index,y2=410,border=False),dict(x1=1280-12*index,y1=735,x2=1510,y2=735,border=False)]
    angle=(index*37+13)*math.pi/180.;ux,uy=math.cos(angle),math.sin(angle)
    distance=100+20*(index%3)
    p=(cx-ux*distance/2,cy-uy*distance/2);q=(cx+ux*distance/2,cy+uy*distance/2)
    offset=(.22,-.3,.38,-.44)[index%4]
    m=dict(width=w,height=h,outline=outline,walls=walls,nodes=[])
    return dict(index=index,split='train' if index<6 else 'holdout',map=m,spawns=[dict(x=p[0],y=p[1],angle=angle+offset),dict(x=q[0],y=q[1],angle=angle+math.pi-offset)],seed=782761+101*index,map_sha256=maphash(m),distance=distance,initial_angle_offset=offset)
def arena(r):return NativeArena(r['map'],r['spawns'],['scout','scout'],seed=r['seed'])
def delta(a,b):return math.remainder(a-b,math.tau)
def evolve(x,y,theta,move,turn,speed,ts,n=4):
    for i in range(n):
        theta+=turn*ts/60.;x+=move*speed*math.cos(theta)/60.;y+=move*speed*math.sin(theta)/60.
    return x,y,theta
def first_type(o,t):
    return {'tankType':t} if o['self']['canChangeTankType'] and o['self']['tankType']!=t else {}
def public_pair(o):
    me=o['self'];e=next(q for q in o['players'] if q['id']!=me['id']);return me,e
class Teacher:
 """Finite public geometric rollout; enemy hypotheses explicit, no safety
 proof claimed for movement. Actual shot independently needs short cert."""
 def choose(self,o,c):
    if o['phase']=='preparation':return first_type(o,'sniper')
    me,e=public_pair(o)
    if any(b['ownerId']==me['id'] for b in o['bullets']):return {}
    x,y,theta=me['x'],me['y'],me['angle'];speed=me['moveSpeed'];turn=me['turnSpeed']
    ex,ey,ea=e['x'],e['y'],e['angle'];esp=e['moveSpeed'];ets=e['turnSpeed']
    walls=[(v['x1'],v['y1'],v['x2'],v['y2']) for v in o['map']['walls']]
    gate=certifier(o,c);available=[k for k in FIRE if gate(ACTIONS[k])]
    possible=available or MOVES
    # Explicit scenario mixture over own rival publicly oriented body
    # (forward, backward, idle; modest turn uncertainty). Not actual actions.
    def scenarios(n):
        return [evolve(ex,ey,ea,m,t,esp,ets,n) for m,t in ((1,0),(0,0),(-1,0),(1,-1),(1,1))]
    sc4=scenarios(4);sc8=scenarios(8)
    def score(p,en,n):
        px,py,a=p;costs=[]
        goal=48.
        for xx,yy,_ in en:
            dx=xx-px;dy=yy-py;d=math.hypot(dx,dy);err=abs(delta(math.atan2(dy,dx),a))
            costs.append(abs(d-goal)+45*err+4*max(0,37-d))
        q=sum(costs)/len(costs)+.25*max(costs)
        # no collision or wall proof from prediction; simply discourage it
        # in the public motion objective. Actual fire proof separate.
        wall=min(point_segment(px,py,*w) for w in walls)
        q+=14*max(0,22-wall)
        for b in o['bullets']:
            if b['ownerId']==me['id']:continue
            dx=px-(b['x']+b['vx']*n/60.);dy=py-(b['y']+b['vy']*n/60.)
            q+=3*max(0,23-math.hypot(dx,dy))
        return q
    roots=[]
    for k in possible:
        v=ACTIONS[k];p=evolve(x,y,theta,v['move'],v['turn'],speed,turn);roots.append((score(p,sc4,4),k,p))
    # Fixed finite width: top 4 first actions, all 15 second legal motions.
    best=None
    for q,k,p in sorted(roots)[:4]:
        follow=min(score(evolve(*p,ACTIONS[j]['move'],ACTIONS[j]['turn'],speed,turn),sc8,8) for j in MOVES)
        val=.5*q+follow
        if best is None or (val,k)<best:best=(val,k)
    return dict(ACTIONS[best[1]])
class Rival:
 """Own active rival with nonstationary pursuit/evasion, equal legal weapons,
 no hidden-state reads. Not Baby and no opponent reference code."""
 def __init__(self,variant):self.variant=variant
 def choose(self,o,c):
    if o['phase']=='preparation':return first_type(o,'heavy' if self.variant%2==0 else 'cruiser')
    me,e=public_pair(o)
    if any(b['ownerId']==me['id'] for b in o['bullets']):return {}
    x,y,theta=me['x'],me['y'],me['angle'];s=me['moveSpeed'];ts=me['turnSpeed'];ex,ey=e['x'],e['y']
    gate=certifier(o,c);possible=[k for k in FIRE if gate(ACTIONS[k])] or MOVES
    # Explicit changing range preference, own independent active pressure.
    goal=54+9*math.sin(.9*o['time']+self.variant)
    def cost(k):
        v=ACTIONS[k];a,b,t=evolve(x,y,theta,v['move'],v['turn'],s,ts)
        d=math.hypot(ex-a,ey-b);err=abs(delta(math.atan2(ey-b,ex-a),t));return abs(d-goal)+32*err+5*max(0,35-d)
    return dict(ACTIONS[min(possible,key=lambda k:(cost(k),k))])
def plan(out):
 out.mkdir(exist_ok=False);rows=[create(i) for i in range(8)];assert len({z['map_sha256'] for z in rows})==len(rows)
 dump(out/'maps.json',rows)
 dump(out/'prereg.json',dict(scope='new synthetic isolated virtual game geometry only; no old maps/opponent tapes. Teacher public two-step movement heuristic and strict actual short certificate; active own rival. No Baby or unauthorised inputs.',source=identity(),map_hashes=[r['map_sha256'] for r in rows],train_indices=list(range(6)),holdout_indices=[6,7],teacher_gate='at least two separate actual own emitted projectile IDs hit enemy without self damage, on at least two distinct new training map geometries; 12 training seats, no holdout inspected before gate. If absent stop, no fitting.',record='full games under original120s/60fps/15Hz, complete terminal or explicit invalid; actual shots vs requests, native rules, no winner artificial start hp or cooldown'))
def run(plan,out,part):
 r=js(plan/'maps.json');rows=[x for x in r if x['split']=='train' and x['index']%2==part];out.mkdir(exist_ok=False)
 facts=[]
 with tempfile.TemporaryDirectory() as tmp:
    oracle=Oracle(tmp)
    for row in rows:
      for seat in (0,1):
        a=arena(row);teacher=Teacher();rival=Rival(row['index']);tape=[];events=[];shots=[];windows=[];move_count=[0,0];trace=hashlib.sha256()
        while not a.terminal:
          acts=[None,None]
          for s in (0,1):
            o,c=a.observation(s);acts[s]=teacher.choose(o,c) if s==seat else rival.choose(o,c)
          if a.tick>=60:
            o,c=a.observation(seat);active=any(b['ownerId']==o['self']['id'] for b in o['bullets']);gate=certifier(o,c)
            window=not active and any(gate(ACTIONS[k]) for k in FIRE)
            if window:windows.append(a.tick)
            if acts[seat].get('fire') and not gate(acts[seat]):raise ValueError('unproved own shot')
            if active and (acts[seat].get('fire') or acts[seat].get('move',0)!=0):raise ValueError('self lock')
            for s in (0,1):move_count[s]+=int(bool(acts[s].get('move',0) or acts[s].get('turn',0)))
            shadow=a.clone();lo=shadow.match.S.nextBulletId;_,emitted=physics(shadow,acts,seat);hi=shadow.match.S.nextBulletId
            if emitted:shots.append(dict(tick=a.tick,lo=lo,hi=hi,emitted=emitted))
          tick=a.tick;tape.append([tick,acts]);trace.update(json.dumps(acts,sort_keys=True,separators=(',',':')).encode()+b'\n')
          events+=oracle.step(a,acts)
          if tick>=60 and a.native_state_bytes()!=shadow.native_state_bytes():raise ValueError('oracle mismatch')
        points,_=a.scores();own=[v for v in events if v['owner']==seat and v['victim']!=seat];selfhits=[v for v in events if v['owner']==seat and v['victim']==seat]
        raw=json.dumps(tape,separators=(',',':')).encode();name=f"{row['index']}-{seat}.json";(out/name).write_bytes(raw)
        f=dict(index=row['index'],seat=seat,map=row['map_sha256'],seed=row['seed'],score=float(points[seat]),outcome={100:'win',50:'draw',0:'loss'}[points[seat]],terminal_sha=nsha(a),tick=a.tick,tape_sha=sha(raw),trace_sha=trace.hexdigest(),tape=name,windows=windows,emitted=sum(z['emitted'] for z in shots),shots=shots,hits=own,self_hits=selfhits,motion_decisions=move_count,actual_distinct_hit_projectiles=len({z['projectile_id'] for z in own}))
        facts.append(f);print(row['index'],seat,f['outcome'],len(windows),f['emitted'],f['actual_distinct_hit_projectiles'],len(selfhits),move_count,flush=True)
 dump(out/'report.json',dict(source=identity(),prereg_sha=sha((plan/'prereg.json').read_bytes()),facts=facts))
def js(p):return json.loads(p.read_bytes())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('command',choices=['plan','run']);p.add_argument('--plan');p.add_argument('--out',required=True);p.add_argument('--part',type=int);a=p.parse_args()
 if a.command=='plan':plan(Path(a.out))
 else:run(Path(a.plan),Path(a.out),a.part)
