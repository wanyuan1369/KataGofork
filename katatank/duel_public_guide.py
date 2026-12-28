"""Experimental public movement prior to seek certified contact windows.
Original game-specific heuristic and net tie-break, distinct from upstream
KataGo. Return all evidence, including a failed ablation. No opponent internals.
"""
import argparse,collections,heapq,json,math
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_pool import Baby,load_maps,new_arena,sha
from katatank.checkpoint import load_checkpoint
from katatank.nn_features import encode_public,ACTIONS
from katatank.trajectory import ModelPrior
from katatank.duel_provenance import identity,setup_id
from katatank.duel_safe_fire import contact,profile
from katatank.duel_forward_cert import certifier
from katatank.native_arena import action
from katatank.duel_hybrid_binding import binding
from katatank.duel_performance_binding import performance_binding,tape_binding
class Guide:
    def __init__(self,style='contact',timing=None,chassis=None):self.chassis=chassis;self.prev=None;self.enemy_v=(0.,0.);self.timing=timing;self.graph=None;self.last=None;self.style=style;self.shelter=None;self.next_cover_tick=-1
    def grid(self,m):
        step=24.;w,h=m['width'],m['height'];nx=math.ceil(w/step);ny=math.ceil(h/step)
        gx,gy=np.meshgrid((np.arange(nx)+.5)*step,(np.arange(ny)+.5)*step);free=np.ones_like(gx,dtype=bool)
        for v in m['walls']:
            ax,ay=v['x1'],v['y1'];dx,dy=v['x2']-ax,v['y2']-ay;t=np.clip(((gx-ax)*dx+(gy-ay)*dy)/max(dx*dx+dy*dy,1e-9),0,1)
            free &= (gx-ax-dx*t)**2+(gy-ay-dy*t)**2>(16+2)**2
        ps=m['outline'];cx=sum(p['x'] for p in ps)/len(ps);cy=sum(p['y'] for p in ps)/len(ps)
        for i,p in enumerate(ps):
            q=ps[(i+1)%len(ps)];dx,dy=q['x']-p['x'],q['y']-p['y'];nx1,ny1=-dy,dx
            if (cx-p['x'])*nx1+(cy-p['y'])*ny1<0:nx1,ny1=-nx1,-ny1
            free &= ((gx-p['x'])*nx1+(gy-p['y'])*ny1)>16*math.hypot(dx,dy)
        self.graph=free;self.gx,self.gy=gx,gy
    def node(self,x,y):
        return tuple(int(v) for v in np.unravel_index(np.argmin(np.where(self.graph,(self.gx-x)**2+(self.gy-y)**2,np.inf)),self.graph.shape))
    def next(self,src,dst):
        if self.last!=dst:
            g=self.graph;dist={dst:0};q=collections.deque([dst]);nxt={}
            while q:
                u=q.popleft();y,x=u
                for yy,xx in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):
                    v=(yy,xx)
                    if 0<=yy<g.shape[0] and 0<=xx<g.shape[1] and g[v] and v not in dist:
                        dist[v]=dist[u]+1;nxt[v]=u;q.append(v)
            self.last=dst;self.nxt=nxt
        u=src
        for _ in range(2):u=self.nxt.get(u,u)
        return self.gx[u],self.gy[u]
    def refuge(self,o,x,y,ex,ey):
        z=o['zone'];m=o['map'];cx,cy=z['cx'],z['cy'];scale=z['scale'];dmax=max(0.,min(m['width'],m['height'])*(.23*scale)-16.)
        if self.style=='orbit':
            theta=math.atan2(y-cy,x-cx)+.7
            return cx+dmax*math.cos(theta),cy+dmax*math.sin(theta)
        if self.shelter is not None and o['tick']<self.next_cover_tick:return self.shelter
        from katatank.duel_forward_cert import clipdist
        best=None
        for ring in (0,.5,1.):
            for j in range(8 if ring else 1):
                xx=cx+ring*dmax*math.cos(j*math.tau/8);yy=cy+ring*dmax*math.sin(j*math.tau/8);u=self.node(xx,yy);xx,yy=float(self.gx[u]),float(self.gy[u])
                walls=sum(clipdist((ex,ey),(xx,yy),w['x1'],w['y1'],w['x2'],w['y2'])<3. for w in m['walls'])
                if not walls: # direct game-projectile lane from observed enemy toward this cell
                    cover=1.
                else:cover=0.
                cost=cover*max(m['width'],m['height'])+.45*math.hypot(xx-x,yy-y)+.7*math.hypot(xx-cx,yy-cy)-.45*math.hypot(xx-ex,yy-ey)
                if best is None or cost<best[0]:best=(cost,xx,yy)
        self.shelter=best[1:];self.next_cover_tick=o['tick']+24;return self.shelter
    def choose(self,o,c,prior,fire_cache=None):
        z=o['self']
        chosen=self.chassis or ('sniper' if self.style=='sniper' else 'scout')
        if o['phase']=='preparation':return {'tankType':chosen} if z['canChangeTankType'] and z['tankType']!=chosen else {}
        e=next(p for p in o['players'] if p['id']!=z['id']);ex,ey=e['x'],e['y']
        if self.prev is not None:
            dt=(o['tick']-self.prev[2])/60
            if dt>0:self.enemy_v=((ex-self.prev[0])/dt,(ey-self.prev[1])/dt)
        self.prev=(ex,ey,o['tick'])
        locked=profile()=='locked-flight-2p-v3'
        if locked and any(b['ownerId']==z['id'] for b in o['bullets']):return {}
        if profile() in ('forward-contact-2p-v2','locked-flight-2p-v3'):
            cached_long=None
            if fire_cache is None:
                gate=certifier(o,c);shots=[i for i,a in enumerate(ACTIONS[7:],7) if a['fire'] and gate(a)]
            else:
                ids,cached_long=fire_cache.bundle(o,c,locked);shots=sorted(ids)
            if not shots and locked:
                from katatank.duel_flight_oracle import full_flight
                if (cached_long if cached_long is not None else full_flight(o,c))[0]:shots=[ACTIONS.index(dict(move=0,turn=0,fire=True))]
            if shots:
                from katatank.duel_timing_head import probability
                if self.timing is None or probability(o,self.timing)>.5:
                    if self.style=='track':
                        # Select among certified shots by alignment and range at
                        # the NEXT documented 10-frame release opportunity.
                        def pose(i):
                            q=ACTIONS[i];x,y,th=z['x'],z['y'],z['angle'];vx,vy=self.enemy_v
                            for _ in range(10):
                                th+=q['turn']*z['turnSpeed']/60;x+=q['move']*z['moveSpeed']*math.cos(th)/60;y+=q['move']*z['moveSpeed']*math.sin(th)/60
                            dx,dy=ex+vx/6-x,ey+vy/6-y;return abs(math.hypot(dx,dy)-54)+55*abs(math.remainder(math.atan2(dy,dx)-th,math.tau))-.01*float(prior[i])
                        return dict(ACTIONS[min(shots,key=pose)])
                    return dict(ACTIONS[max(shots,key=lambda i:float(prior[i]))])
        elif contact(o,c):return {'move':0,'turn':0,'fire':True}
        if self.graph is None:self.grid(o['map'])
        e=next(p for p in o['players'] if p['id']!=z['id']);x,y,ang=z['x'],z['y'],z['angle'];ex,ey=e['x'],e['y'];zone=o['zone']
        # Search for a reachable window. Once the circle shrinks, prefer staying
        # inside the public zone to chasing an uncertifiable shot.
        d=math.hypot(ex-x,ey-y)
        tx,ty=(ex,ey) if o['time']<zone['startSeconds'] else (zone['cx'],zone['cy'])
        if self.style not in ('contact','sniper','track'):tx,ty=self.refuge(o,x,y,ex,ey)
        src=self.node(x,y);dst=self.node(tx,ty)
        if math.hypot(tx-x,ty-y)>96:tx,ty=self.next(src,dst)
        want=math.atan2(ty-y,tx-x);v=z['moveSpeed'];turn=z['turnSpeed'];near=self.style in ('contact','sniper','track') and d<100 and o['time']<zone['startSeconds']
        # Original prior only resolves near-ties in this explicitly hybrid
        # exploration policy. It must not be represented as NN-only strength.
        score=[]
        for i,a in enumerate(ACTIONS[7:],7):
            if a['fire']:continue
            mx,my=x,y;th=ang;cost=0.
            for frame in range(1,17):
                th+=a['turn']*turn/60;mx+=a['move']*v*math.cos(th)/60;my+=a['move']*v*math.sin(th)/60
                if frame in (4,8,12,16):
                    ix=min(self.graph.shape[1]-1,max(0,int(mx/24)));iy=min(self.graph.shape[0]-1,max(0,int(my/24)))
                    if not self.graph[iy,ix]:cost+=40
                    for b in o['bullets']:
                        if b['ownerId']==z['id']:continue
                        dist=math.hypot(mx-b['x']-b['vx']*frame/60,my-b['y']-b['vy']*frame/60);cost+=8*max(0,32-dist)
            if self.style=='track' and near:
                tx,ty=ex+self.enemy_v[0]*16/60,ey+self.enemy_v[1]*16/60
            angle=abs(math.remainder(math.atan2(ty-my,tx-mx)-th,math.tau))
            distance=math.hypot(tx-mx,ty-my)
            cost+=(abs(distance-(54 if self.style=='track' else 45)) if near else distance)+(31 if near else 5)*angle - .1*float(prior[i])
            score.append((cost,i))
        return dict(ACTIONS[min(score)[1]])
def choose_with_cache(o,c,model,guide,decision_cache=None):
    # Same execution branch used by the exact diagnostic reconstruction.
    from katatank.duel_decision_cache import run_policy
    return run_policy(o,c,model,guide,encode_public,decision_cache)
def main():
    import time,hashlib
    p=argparse.ArgumentParser()
    for k in ('maps','opponent','checkpoint','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--decision-cache',choices=['off','on']);p.add_argument('--chassis',choices=['scout','cruiser','barrage','sniper','heavy','assault']);p.add_argument('--timing-head');p.add_argument('--start',type=int,default=0);p.add_argument('--seats',choices=['both','0','1'],default='both');p.add_argument('--style',choices=['contact','cover','orbit','sniper','track'],default='contact');p.add_argument('--count',type=int,default=8);a=p.parse_args();torch.set_num_threads(1)
    t=load_checkpoint(a.checkpoint);model=ModelPrior(t.model);code=identity();maps=load_maps(a.maps)[a.start:a.start+a.count];timing=json.loads(Path(a.timing_head).read_text()) if a.timing_head else None
    if not maps or (timing and timing['schema']!='public-timing-geometry-v1'):raise ValueError('map or head')
    if set(t.state.get('tank_train_maps',[]))&{g for g,_ in maps}:raise ValueError('map overlap')
    if profile()=='locked-flight-2p-v3':
        from katatank.duel_flight_oracle import compiler
        compiler()  # initialization, counted separately from decision budget
    folder=Path(a.out+'.tapes');folder.mkdir(exist_ok=False)
    with open(a.out,'x',buffering=1) as output:
        for g,row in maps:
            for seat in ((0,1) if a.seats=='both' else (int(a.seats),)):
                arena=new_arena(row);guide=Guide(a.style,timing,a.chassis);op=Baby(a.opponent);peak=[0.,0.];calls=[0,0];tape=[];h=hashlib.sha256();f=dict(outcome='invalid',invalid=None,map_sha256=g,setup_sha256=setup_id(row),seed=row['seed'],model_sha256=sha(a.checkpoint),seat=seat,opponent=op.info,source=code,policy='experimental_public_'+a.style+'_guide_with_network_tiebreak_not_pure_KataGo',initial_type_override=a.chassis,timing_head_sha256=sha(a.timing_head) if a.timing_head else None,trained_geometry=t.state.get('tank_train_maps',[]))
                f['policy_binding']=binding(f['model_sha256'],code,a.style,a.chassis,f['timing_head_sha256']) if a.decision_cache is None else performance_binding(f['model_sha256'],code,a.decision_cache,a.style,a.chassis,f['timing_head_sha256'])
                if a.decision_cache is not None:f['decision_cache']=a.decision_cache
                try:
                    while not arena.terminal:
                        moves=[None,None]
                        for s in (0,1):
                            o,c=arena.observation(s);at=time.perf_counter()
                            if s==seat:
                                moves[s]=choose_with_cache(o,c,model,guide,a.decision_cache)
                            else:moves[s]=op.call(o,c)
                            action(moves[s]);elapsed=(time.perf_counter()-at)*1000;peak[s]=max(peak[s],elapsed);calls[s]+=1
                            if elapsed>100:raise TimeoutError('deadline')
                        tape.append([arena.tick,moves]);h.update(json.dumps(moves,separators=(',',':'),sort_keys=True).encode()+b'\n');arena.advance(moves)
                    points,_=arena.scores();raw,c=arena.native_state_bytes();q=folder/(g+'-'+str(seat)+'.json');q.write_text(json.dumps(tape,separators=(',',':')))
                    f.update(outcome={0:'loss',50:'draw',100:'win'}[points[seat]],scores=[points[0],points[1]],terminal_state_sha256=hashlib.sha256(raw+bytes(c)).hexdigest(),tape_file_sha256=sha(q),trace_sha256=h.hexdigest(),native_fallback_frames=0)
                    if a.decision_cache is not None:f['tape_policy_sha256']=tape_binding(f['policy_binding'],f['tape_file_sha256'],f['trace_sha256'])
                except Exception as err:f['invalid']=dict(reason=type(err).__name__,tick=arena.tick)
                finally:op.close()
                f.update(tick=arena.tick,peak_ms=peak,calls=calls);print(json.dumps(f),file=output)
if __name__=='__main__':main()
