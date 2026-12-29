"""R132 original-C historical geometry and finite own-response navigation test.
No opponent execution or future replay actions in any new branch, no training.
"""
from katatank.duel_r119_fit import BASE,identity,read,dump,digest,sha,load_checkpoint,model_fingerprint
from katatank.duel_event_oracle import Oracle
from katatank.duel_flight_oracle import compiler
from katatank.duel_r118_joint import native_sha
from katatank.duel_2p_train import new_arena
from katatank.duel_wall_motion_features import project,pose4,walls_from
from katatank.duel_r118_joint import public_hint
from katatank.duel_r109_safe_rival import safe_rival,RESPONSE_ID
from katatank.nn_features import encode_public,ACTIONS
from katatank.nn_model import forward
from katatank.native_arena import action
from katatank.referee_build import load
from katatank.duel_safe_fire import point_segment
from katatank.duel_fire_funnel import physics
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np,torch,json,math,tempfile,time,ctypes as C,heapq,gzip
OLD=BASE/'r126-native';OUT=BASE/'r132-route'
CK=BASE/'r124-schedule/trained.ckpt';FP='b02c43942383a2df82ff14ed8accfcb8576ea34a1756ed77397a679b0fed02c0'
FIRE=np.array([bool(x.get('fire')) for x in ACTIONS]);MODES=('nn','contact','route');EPS=16.05
def hp(a):return [float(t.hp) for t in a.match.S.tanks[:2]]
def xy(t):return (float(t.x),float(t.y))
def dist(a,b):return math.hypot(a[0]-b[0],a[1]-b[1])
def orientation(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def segdist(a,b,c,d):
    if max(a[0],b[0])>=min(c[0],d[0]) and max(c[0],d[0])>=min(a[0],b[0]) and max(a[1],b[1])>=min(c[1],d[1]) and max(c[1],d[1])>=min(a[1],b[1]) and orientation(a,b,c)*orientation(a,b,d)<=0 and orientation(c,d,a)*orientation(c,d,b)<=0:return 0.
    return min(point_segment(*a,*c,*d),point_segment(*b,*c,*d),point_segment(*c,*a,*b),point_segment(*d,*a,*b))
class Graph:
    """Only public node coordinates/neighbors and public wall geometry."""
    def __init__(self,m):
        self.p={int(q['id']):(float(q['x']),float(q['y'])) for q in m['nodes']};self.adj={k:[] for k in self.p}
        self.w=[((float(q['x1']),float(q['y1'])),(float(q['x2']),float(q['y2']))) for q in m['walls']]
        cand={tuple(sorted((int(q['id']),int(j)))) for q in m['nodes'] for j in q['neighbors'] if j!=q['id']}
        self.edge_records=[]
        for i,j in sorted(cand):
            assert i in self.p and j in self.p
            clearance=self.clearance(self.p[i],self.p[j]);good=clearance>EPS
            self.edge_records.append(dict(edge=[i,j],clearance=clearance,accepted=good))
            if good:
                z=dist(self.p[i],self.p[j]);self.adj[i].append((j,z));self.adj[j].append((i,z))
        self.cache={};self.component={};c=0
        for i in self.p:
            if i in self.component:continue
            self.component[i]=c;q=[i]
            while q:
                j=q.pop()
                for k,_ in self.adj[j]:
                    if k not in self.component:self.component[k]=c;q.append(k)
            c+=1
        self.components=c
    def clearance(self,a,b):return min(segdist(a,b,c,d) for c,d in self.w)
    def nearest(self,x):return min(self.p,key=lambda i:(dist(self.p[i],x),i))
    def visible(self,x,cap=3):
        # Conservative exact short connections; no unchecked shortcut.
        out=[]
        for i in sorted(self.p,key=lambda k:dist(self.p[k],x))[:12]:
            z=dist(self.p[i],x)
            if z>192:break
            if self.clearance(x,self.p[i])>EPS:out.append((i,z))
            if len(out)>=cap:break
        return out
    def distances(self,goal):
        if goal not in self.cache:
            d={goal:0.};q=[(0.,goal)]
            while q:
                z,i=heapq.heappop(q)
                if z!=d[i]:continue
                for j,w in self.adj[i]:
                    if z+w<d.get(j,math.inf):d[j]=z+w;heapq.heappush(q,(z+w,j))
            self.cache[goal]=d
        return self.cache[goal]
    def connect(self,x,goal):
        d=self.distances(goal);vis=[(k,z+d[k],z) for k,z in self.visible(x) if k in d]
        return min(vis,key=lambda q:(q[1],q[0])) if vis else None
    def route(self,x,goal):
        q=self.connect(x,goal)
        if q is None:return None,None,None
        node,cost,link=q;d=self.distances(goal)
        if link<12 and node!=goal:
            options=[(w+d[j],j) for j,w in self.adj[node] if j in d and d[j]<d[node]]
            if options:
                # Start nearly at its center; exact current-to-next is checked.
                nxt=min(options)[1]
                if self.clearance(x,self.p[nxt])>EPS:node=nxt
        return node,cost,link
def frame_motion(a,acts,walls):
    """Independent native C one-frame replay + wall-only pre-push algebra."""
    b=a.clone();S=b.match.S
    for i,cmd in enumerate(acts):
        q=action(cmd);t=S.tanks[i];t.mv,t.tn,t.fire=q['move'],q['turn'],int(q['fire'])
    out=[]
    for _ in range(4):
        if b.terminal:break
        pos=[xy(t) for t in S.tanks[:2]];theta=[float(t.angle) for t in S.tanks[:2]]
        free=[];wall=[]
        for i,t in enumerate(S.tanks[:2]):
            ang=t.angle+t.tn*t.turnSpeed/60.;mv=t.mv*t.moveSpeed/60.;p=(t.x+math.cos(ang)*mv,t.y+math.sin(ang)*mv);free.append(p);wall.append(project(*p,walls))
        sep=dist(*wall);tick=b.tick;load()._LIB.step_n_frames(C.byref(S),1)
        after=[xy(t) for t in S.tanks[:2]];angle=[float(t.angle) for t in S.tanks[:2]]
        if sep>32+1e-7:
            assert max(dist(wall[i],after[i]) for i in (0,1))<1e-7
        out.append(dict(tick=tick,before=pos,after=after,rotation=[angle[i]-theta[i] for i in (0,1)],free=free,projected=wall,prepush_sep=sep,wall_projection=[dist(free[i],wall[i]) for i in (0,1)],push_residual=[dist(wall[i],after[i]) for i in (0,1)]))
    return b,out
def motion_summary(frames,seat):
    if not frames:return dict(frames=0)
    own=seat;other=1-seat;start=frames[0]['before'];end=frames[-1]['after']
    own_path=sum(dist(r['before'][own],r['after'][own]) for r in frames);rival_path=sum(dist(r['before'][other],r['after'][other]) for r in frames)
    oclose=sum(dist(r['before'][own],r['before'][other])-dist(r['after'][own],r['before'][other]) for r in frames)
    eclose=sum(dist(r['after'][own],r['before'][other])-dist(r['after'][own],r['after'][other]) for r in frames)
    return dict(frames=len(frames),own_path=own_path,enemy_path=rival_path,own_net=dist(start[own],end[own]),enemy_net=dist(start[other],end[other]),own_turn_signed=sum(r['rotation'][own] for r in frames),own_turn_abs=sum(abs(r['rotation'][own]) for r in frames),enemy_turn_abs=sum(abs(r['rotation'][other]) for r in frames),own_wall_projection_frames=sum(r['wall_projection'][own]>1e-7 for r in frames),enemy_wall_projection_frames=sum(r['wall_projection'][other]>1e-7 for r in frames),own_wall_projection_total=sum(r['wall_projection'][own] for r in frames),own_stopped_frames=sum(dist(r['before'][own],r['after'][own])<1e-7 for r in frames),push_possible_frames=sum(r['prepush_sep']<=32+1e-7 for r in frames),own_push_residual_frames=sum(r['push_residual'][own]>1e-7 for r in frames),own_closing_contribution=oclose,enemy_closing_contribution=eclose,initial_distance=dist(*start),final_distance=dist(*end))
def register():
    OUT.mkdir(exist_ok=False);maps=read(OLD/'maps.json');reg=read(OLD/'registration.json')
    graphs=[Graph(r['map']) for r in maps];graph_proofs=[dict(map=i,nodes=len(g.p),components=g.components,edges=g.edge_records,accepted=sum(q['accepted'] for q in g.edge_records),rejected=sum(not q['accepted'] for q in g.edge_records)) for i,g in enumerate(graphs)]
    dump(OUT/'graph-proofs.json',graph_proofs)
    refs=[];roots={};matches=[];hist=OUT/'historical';hist.mkdir();rootdir=OUT/'roots';rootdir.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for arm in ('warm','no-warm'):
            rr=read(OLD/arm/'report.json')
            for r in rr['facts']:
                k=r['key'];i,seat=k['index'],k['seat'];src=OLD/arm/f'{i}-{seat}';assert r==read(src/'result.json') and r['trace_sha']==digest(src/'trace.jsonl')
                refs.append(dict(arm=arm,map=i,seat=seat,valid=r['valid'],result_sha=digest(src/'result.json'),trace_sha=r['trace_sha']))
                if not r['valid']:continue
                a=new_arena(maps[i]);walls=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in maps[i]['map']['walls'])
                first=r['first_damage'];requested=[60];early=None
                if first is not None and first-240>=60:
                    early=(first-240)//4*4
                    if early!=60:requested.append(early)
                got=[];frames=[];events=[];ownacts=Counter()
                for rec in [json.loads(x) for x in (src/'trace.jsonl').read_text().splitlines()]:
                    tick=a.tick;assert tick==rec['tick'] and native_sha(a)==rec['state_before'] and hp(a)==rec['hp_before'] and rec['applied']
                    if tick in requested:
                        key=sha((k['map_sha']+':'+str(seat)+':'+native_sha(a)).encode())
                        got.append(key);o,c=a.observation(seat);b,ch=a.native_state_bytes()
                        if key not in roots:
                            fn=rootdir/(key+'.bin');fn.write_bytes(b)
                            roots[key]=dict(id=key,map=i,seat=seat,tick=tick,state_sha=native_sha(a),bin_sha=digest(fn),changes=list(ch),origin=[],goal=graphs[i].nearest((next(t for t in o['players'] if t['id']!=o['self']['id'])['x'],next(t for t in o['players'] if t['id']!=o['self']['id'])['y'])),public_sha=sha(json.dumps([o,c],sort_keys=True,separators=(',',':')).encode()))
                        roots[key]['origin'].append(dict(arm=arm,map=i,seat=seat,tick=tick,first_damage=first,trace_sha=r['trace_sha']))
                    acts=rec['actions'];pre=hp(a);shadow,ff=frame_motion(a,acts,walls) if tick>=60 else (None,[])
                    ev=oracle.step(a,acts);events+=ev
                    if shadow is not None:assert shadow.native_state_bytes()==a.native_state_bytes()
                    assert hp(a)==rec['hp_after'] and native_sha(a)==rec['state_after'] and ev==rec['events']
                    if tick>=60:ownacts[rec['own_response_index']]+=1
                    if tick>=60 and (first is None or tick<first):frames.extend(ff)
                assert a.terminal and native_sha(a)==r['terminal_state_sha'] and hp(a)==r['final_hp'] and events==r['events']
                assert len(got)==len(requested)
                hfile=hist/f'{arm}-{i}-{seat}.json.gz'
                with gzip.open(hfile,'wt') as f:json.dump(frames,f,separators=(',',':'))
                ms=motion_summary(frames,seat);ms.update(arm=arm,map=i,seat=seat,first_damage=first,early_root_tick=early,roots=got,frames_sha=digest(hfile),actual_own_actions=dict(ownacts))
                matches.append(ms)
    assert len(refs)==16 and len(matches)==14
    dump(OUT/'historical-summary.json',matches);dump(OUT/'roots.json',list(roots.values()))
    dump(OUT/'registration.json',dict(source=identity(),old_registration_sha=digest(OLD/'registration.json'),old_maps_sha=digest(OLD/'maps.json'),old_refs=refs,graph_proofs_sha=digest(OUT/'graph-proofs.json'),roots_sha=digest(OUT/'roots.json'),history_sha=digest(OUT/'historical-summary.json'),models=dict(nn_sha=digest(CK),nn_fp=FP,nn_profile='R126 no-warm R124 fixed all roots'),root_rule='valid 14/16 only, tick60 and floor-to4(first injury decision−240) if at least60; dedup map+seat+native SHA. Excluded two actual deadline-invalid tapes explicitly; no historical future actions in new branches.',branch_rule='three modes NN/contact/route, same current fixed original V3-safe own opponent and 30 joint decisions max or natural terminal; no artificial terminal, no rewards/labels. Graph static public nodes/edge exact clearance >16.05; target root fixed enemy node for metric only, dynamic observed enemy node for actor. Local clock evidence for both.',scope='diagnostic first, no new Baby/official/local machine/train; original C historical replay and new finite own-response branches only.'))
def restored(row,root):
    a=new_arena(row);fn=OUT/'roots'/(root['id']+'.bin');assert digest(fn)==root['bin_sha']
    a.match.S=load().CMatchState.from_buffer_copy(fn.read_bytes());a.match.changes_left=root['changes'];assert native_sha(a)==root['state_sha'] and a.tick==root['tick']
    return a
def route_action(o,c,mask,g):
    me=o['self'];enemy=next(x for x in o['players'] if x['id']!=me['id']);x=(me['x'],me['y']);y=(enemy['x'],enemy['y']);d=dist(x,y)
    if d<=112 or (mask&FIRE).any() or any(b['ownerId']==me['id'] for b in o['bullets']):
        return public_hint(o,mask),dict(mode='near-contact-or-own-lock')
    glinks=g.visible(y);goal=glinks[0][0] if glinks else g.nearest(y)
    node,cost,link=g.route(x,goal);fallback=node is None;target=g.p[node] if node is not None else g.p[g.nearest(x)]
    best=None
    for k in np.flatnonzero(mask&~FIRE):
        cmd=ACTIONS[k];px,py,theta=pose4(o,cmd['move'],cmd['turn']);z=(px,py)
        # Only selected candidate predicts own wall-resolved motion, not opponent pushes.
        align=abs(math.remainder(math.atan2(target[1]-py,target[0]-px)-theta,math.tau))
        gap=dist(z,target);cl=g.clearance(z,z)
        if fallback:
            value=(0 if cl>EPS else 1,max(0.,EPS-cl),gap+12*align,int(k))
        else:value=(0 if g.clearance(z,target)>EPS else 1,gap+12*align,int(k))
        if best is None or value<best[0]:best=(value,int(k))
    return best[1],dict(mode='route' if not fallback else 'unproved-wall-contact-recovery',goal=goal,node=node,target=target,cost=cost)
def branch(root,row,g,nn,mode,oracle):
    a=restored(row,root);seat=root['seat'];goal=root['goal'];start=xy(a.match.S.tanks[seat]);cc=g.connect(start,goal);initial_route=cc[1] if cc else None;first_hp=hp(a);funnel=[];events=[];frames=[];tape=[];walls=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in row['map']['walls']);own_nodes=[g.nearest(start)]
    for _ in range(30):
        if a.terminal:break
        acts=[None,None];ms=[0.,0.];o,c=a.observation(seat);info={}
        for i in (seat,1-seat):
            st=time.perf_counter_ns();obs,conf=a.observation(i)
            if i!=seat:acts[i]=safe_rival(obs,conf)
            else:
                en=encode_public(obs,conf);mask=en[2]
                if mode=='nn':
                    with torch.inference_mode():z=forward(nn,*[torch.from_numpy(np.stack([v])) for v in en])[0][0,0].numpy()
                    ix=int(np.argmax(z))
                elif mode=='contact':ix=public_hint(obs,mask)
                else:ix,info=route_action(obs,conf,mask,g)
                assert ix is not None and mask[ix];acts[i]=dict(ACTIONS[ix]);fire_window=bool((mask&FIRE).any())
            ms[i]=(time.perf_counter_ns()-st)/1e6
        tick=a.tick;sh,ff=frame_motion(a,acts,walls);tmp=a.clone();_,em=physics(tmp,acts,seat);ev=oracle.step(a,acts);assert sh.native_state_bytes()==tmp.native_state_bytes()==a.native_state_bytes()
        frames+=ff;events+=ev;now=xy(a.match.S.tanks[seat]);own_nodes.append(g.nearest(now));qr=g.connect(now,goal);cost=None if qr is None else qr[1]
        funnel.append(dict(tick=tick,action=ix,clock=ms,fire_window=fire_window,requested=bool(FIRE[ix]),emitted=em,events=ev,public_route=info,after_state=native_sha(a),after_xy=now,fixed_goal_distance=cost,hp=hp(a)))
        tape.append([tick,acts])
    end=xy(a.match.S.tanks[seat]);ec=g.connect(end,goal);final_route=ec[1] if ec else None;x=np.array([q['clock'] for q in funnel]);peak=list(map(float,x.max(0)))
    mn=motion_summary(frames,seat);mn.update(root=root['id'],map=root['map'],seat=seat,mode=mode,root_tick=root['tick'],steps=len(funnel),terminal=a.terminal,end_tick=a.tick,end_sha=native_sha(a),own_nodes=own_nodes,visited_node_count=len(set(own_nodes)),node_changes=sum(x!=y for x,y in zip(own_nodes,own_nodes[1:])),fixed_goal=goal,initial_route_distance=initial_route,final_route_distance=final_route,fixed_route_gain=None if initial_route is None or final_route is None else initial_route-final_route,own_hp_start=first_hp[seat],own_hp_end=hp(a)[seat],enemy_hp_start=first_hp[1-seat],enemy_hp_end=hp(a)[1-seat],own_hits=sum(q['owner']==seat and q['victim']!=seat for q in events),self_hits=sum(q['owner']==q['victim']==seat for q in events),own_emitted=sum(q['emitted'] for q in funnel),windows=sum(q['fire_window'] for q in funnel),peak_clock=peak,over100=[int(sum(x[:,i]>100)) for i in range(2)],rival=RESPONSE_ID)
    return mn,tape,funnel,frames
def run(part):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(OUT/'registration.json');assert reg['source']==identity() and reg['old_maps_sha']==digest(OLD/'maps.json') and reg['roots_sha']==digest(OUT/'roots.json')
    maps=read(OLD/'maps.json');graphs=[Graph(x['map']) for x in maps];roots=read(OUT/'roots.json');nn=load_checkpoint(CK,expected_file_sha256=reg['models']['nn_sha'],expected_no_lr_warmup=True).model.eval();assert model_fingerprint(nn)==FP
    compiler();folder=OUT/f'part{part}';folder.mkdir(exist_ok=False);facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for index,root in enumerate(roots):
            if index%2!=part:continue
            d=folder/root['id'];d.mkdir()
            for mode in MODES:
                s,t,f,frames=branch(root,maps[root['map']],graphs[root['map']],nn,mode,oracle);p=d/(mode+'.json.gz')
                with gzip.open(p,'wt') as o:json.dump(dict(tape=t,funnel=f,frames=frames),o,separators=(',',':'))
                s['trace_sha']=digest(p);dump(d/(mode+'-report.json'),s);facts.append(s)
            print('R132',part,index,[(q['mode'],q['fixed_route_gain'],q['own_wall_projection_frames']) for q in facts[-3:]],flush=True)
    dump(folder/'report.json',dict(source=identity(),registration_sha=digest(OUT/'registration.json'),part=part,facts=facts))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':register()
    else:run(int(sys.argv[1]))
