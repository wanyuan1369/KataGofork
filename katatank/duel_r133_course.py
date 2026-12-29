"""Ordinary-size full public route/contact diagnostics, not a neural teacher."""
from katatank.duel_r132_route import BASE,Graph,route_action,public_hint,safe_rival,RESPONSE_ID,encode_public,ACTIONS,FIRE,frame_motion,motion_summary,physics,xy,dist,identity,read,dump,digest,sha,Oracle,compiler,native_sha,load,pose4
from katatank.native_arena import NativeArena
from pathlib import Path
import json,numpy as np,math,heapq,torch,tempfile,time,re,gzip,tarfile,os
OUT=BASE/'r133-course';ARMS=('contact','route');RIVALS=('chase','graph')
SEEDS=(1330711,1330712,1330713,1330714)
def geom(m):return sha(json.dumps(m,sort_keys=True,separators=(',',':')).encode())
def make(seed,i):
    rng=np.random.default_rng(seed);cols,rows=18,12;cs=96;w,h=cols*cs,rows*cs;n=cols*rows
    def neighbors(k):
        x,y=k%cols,k//cols
        return [j for j in (k-1 if x else -1,k+1 if x<cols-1 else -1,k-cols if y else -1,k+cols if y<rows-1 else -1) if j>=0]
    # Authored DFS spanning tree guarantees connectivity; add fixed 45% extra
    # grid edges independently via new seed, not any old geometry.
    unseen=set(range(n));root=int(rng.integers(n));unseen.remove(root);stack=[root];opened=set()
    while stack:
        k=stack[-1];cand=[j for j in neighbors(k) if j in unseen]
        if not cand:stack.pop();continue
        j=int(rng.choice(cand));unseen.remove(j);opened.add(tuple(sorted((k,j))));stack.append(j)
    all_edges={(k,j) for k in range(n) for j in neighbors(k) if k<j}
    for e in sorted(all_edges-opened):
        if rng.random()<.45:opened.add(e)
    # The near-central four cells are mutually connected, as ordinary open
    # chamber; still retain the independent random outer maze.
    center={5*cols+8,5*cols+9,6*cols+8,6*cols+9}
    opened|={e for e in all_edges if e[0] in center and e[1] in center}
    pts=[(0,0),(w,0),(w,h),(0,h)]
    walls=[dict(x1=x,y1=y,x2=x1,y2=y1,border=True) for (x,y),(x1,y1) in zip(pts,pts[1:]+pts[:1])]
    for a,b in sorted(all_edges-opened):
        x,y=a%cols,a//cols
        if b==a+1:xx=(x+1)*cs;walls.append(dict(x1=xx,y1=y*cs,x2=xx,y2=(y+1)*cs,border=False))
        else:yy=(y+1)*cs;walls.append(dict(x1=x*cs,y1=yy,x2=(x+1)*cs,y2=yy,border=False))
    nodes=[dict(id=k,x=(k%cols+.5)*cs,y=(k//cols+.5)*cs,neighbors=sorted(j for j in neighbors(k) if tuple(sorted((k,j))) in opened)) for k in range(n)]
    corners=((0,n-1),(cols-1,n-cols),(n-1,0),(n-cols,cols-1))[i]
    sp=[dict(x=nodes[k]['x'],y=nodes[k]['y'],angle=math.atan2(h/2-nodes[k]['y'],w/2-nodes[k]['x'])) for k in corners]
    m=dict(mapVersion='r133-authored-grid-v1',cols=cols,rows=rows,cellSize=cs,width=w,height=h,shape='rectangle',outline=[dict(x=x,y=y) for x,y in pts],walls=walls,nodes=nodes,centerNodes=sorted(center),cells=[],bulletRadius=5,perTypeBulletRadius=True)
    return dict(index=i,map=m,map_sha=geom(m),spawns=sp,seed=seed,types=['scout','scout'],scope='new own ordinary 18x12 96-unit maze, DFS+fixed45% loop additions; two opposite corner legal scout starts')
def arena(row):return NativeArena(row['map'],row['spawns'],row['types'],seed=row['seed'])
def register():
    # New preregistrations require an independently prepared digest-only list;
    # never recursively inspect old private metadata or gate-closed geometry.
    # Historical R133 source/result are immutably archived separately.
    path=Path(os.environ["KATATANK_DEVELOPER_DIGEST_LIST"])
    d=read(path);expect=os.environ["KATATANK_DEVELOPER_DIGEST_SHA256"]
    if digest(path)!=expect or set(d)!={"schema","geometry_sha256"} or d["schema"]!="katatank-independent-geometry-exclusion-v1":
        raise ValueError("independently reviewed digest-only exclusion manifest required")
    if not isinstance(d["geometry_sha256"],list) or not d["geometry_sha256"] or len(d["geometry_sha256"])!=len(set(d["geometry_sha256"])) or any(not isinstance(x,str) or not re.fullmatch(r"[0-9a-f]{64}",x) for x in d["geometry_sha256"]):
        raise ValueError("invalid digest-only map exclusion")
    known=set(d["geometry_sha256"]);metadata=[dict(scope="independent-digest-only",sha=expect)]
    OUT.mkdir(exist_ok=False)
    rows=[make(s,i) for i,s in enumerate(SEEDS)];assert len({q['map_sha'] for q in rows})==4 and not any(q['map_sha'] in known for q in rows)
    proofs=[]
    for row in rows:
        g=Graph(row['map']);a=arena(row);assert g.components==1 and all(x['accepted'] for x in g.edge_records)
        for s in row['spawns']:assert g.clearance((s['x'],s['y']),(s['x'],s['y']))>16.05
        proofs.append(dict(map=row['index'],map_sha=row['map_sha'],nodes=len(g.p),edges=g.edge_records,components=g.components,walls=len(row['map']['walls']),initial_state=native_sha(a),shortest_corner_graph_distance=g.distances(g.nearest((row['spawns'][1]['x'],row['spawns'][1]['y'])))[g.nearest((row['spawns'][0]['x'],row['spawns'][0]['y']))]))
    dump(OUT/'maps.json',rows);dump(OUT/'graph-proofs.json',proofs)
    keys=[(i,s,a,r) for i in range(4) for s in (0,1) for a in ARMS for r in RIVALS]
    dump(OUT/'registration.json',dict(source=identity(),maps_sha=digest(OUT/'maps.json'),graph_proofs_sha=digest(OUT/'graph-proofs.json'),excluded_metadata=metadata,keys=keys,seed_set=SEEDS,prep='both keep scout throughout fixed 15 prep decisions; no changing model or chassis; movement factor only',own_actor='contact=R118 public_hint on original V3 legal mask; route=R132 exact route_action (same contact when <=112/certified fire/own-shell hold), only far route differs',opponents=dict(chase=RESPONSE_ID,graph='R133 independent public graph pursuit with farther speed/heading cost, original R109 contact when <=112/valid fire/own shell; same V3 mask'),scope='32 natural original-C full own public games, clocks both, actual own/enemy spawn/owner attribution, toxic and simultaneous KO distinguished; no MCTS or NN training labels, no Baby/official. Geometry authored not official map generator.'))
def graph_rival(o,c,mask,g):
    """Separate response: graph approach, safe rival close, not own R132 scoring."""
    me=o['self'];enemy=next(x for x in o['players'] if x['id']!=me['id']);x=(me['x'],me['y']);y=(enemy['x'],enemy['y'])
    if dist(x,y)<=112 or (mask&FIRE).any() or any(b['ownerId']==me['id'] for b in o['bullets']):
        return safe_rival(o,c,mask)
    links=g.visible(y);goal=links[0][0] if links else g.nearest(y)
    node,cost,_=g.route(x,goal);target=g.p[node] if node is not None else g.p[g.nearest(x)]
    def score(k):
        ac=ACTIONS[k];px,py,theta=pose4(o,ac['move'],ac['turn']);p=(px,py)
        angle=abs(math.remainder(math.atan2(target[1]-py,target[0]-px)-theta,math.tau))
        cl=g.clearance(p,target);near=dist(p,target)
        # Stronger heading penalty, allow backward drive when alignment merits.
        return (0 if cl>16.05 else 1,near+22*angle+.15*abs(ac['turn']),int(k))
    ids=np.flatnonzero(mask&~FIRE);return dict(ACTIONS[min(ids,key=score)])
def game(row,g,seat,own,opp,oracle):
    a=arena(row);walls=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in row['map']['walls'])
    start=[xy(t) for t in a.match.S.tanks[:2]];goal=g.nearest(start[1-seat]);startcost=g.connect(start[seat],goal);dists=g.distances(goal)
    tape=[];funnel=[];events=[];frames=[];nodes=[g.nearest(start[seat])];first=None;calls=[[],[]];emitted=[0,0];route_mode=0
    while not a.terminal:
        acts=[None,None];tick=a.tick;infos={};ms=[0.,0.];actual_own=None;fire_window=False
        prehp=[float(t.hp) for t in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2])
        for i in (seat,1-seat):
            st=time.perf_counter_ns();o,c=a.observation(i)
            if tick<60:acts[i]={}
            else:
                en=encode_public(o,c);mask=en[2]
                if i==seat:
                    if own=='contact':idx=public_hint(o,mask)
                    else:idx,infos=route_action(o,c,mask,g)
                    assert idx is not None and mask[idx];acts[i]=dict(ACTIONS[idx]);actual_own=idx;fire_window=bool((mask&FIRE).any());route_mode+=int(infos.get('mode')=='route')
                elif opp=='chase':acts[i]=safe_rival(o,c,mask)
                else:acts[i]=graph_rival(o,c,mask,g)
            ms[i]=(time.perf_counter_ns()-st)/1e6;calls[i].append(ms[i])
        em=[0,0]
        if tick>=60:
            sh,ff=frame_motion(a,acts,walls)
            for i in (0,1):tmp=a.clone();_,em[i]=physics(tmp,acts,i);assert tmp.native_state_bytes()==sh.native_state_bytes()
            frames+=ff
        ev=oracle.step(a,acts);events+=ev;emitted=[x+y for x,y in zip(emitted,em)]
        if tick>=60:assert sh.native_state_bytes()==a.native_state_bytes()
        posthp=[float(t.hp) for t in a.match.S.tanks[:2]]
        if first is None and (posthp[seat]<prehp[seat] or a.match.S.stormHits[seat]>storm[seat] or any(q['victim']==seat for q in ev)):first=tick
        now=xy(a.match.S.tanks[seat]);nodes.append(g.nearest(now))
        tape.append([tick,acts]);funnel.append(dict(tick=tick,actor_idx=actual_own,ms=ms,fire_window=fire_window,requested=bool(acts[seat].get('fire',False)),emitted=em,events=ev,hp_before=prehp,hp_after=posthp,storm=list(a.match.S.stormHits[:2]),own_node=nodes[-1],own_xy=now,actor_route=infos,after_sha=native_sha(a)))
    pts,_=a.scores();own_hp=float(a.match.S.tanks[seat].hp);enemy_hp=float(a.match.S.tanks[1-seat].hp)
    ownhits=sum(q['owner']==seat and q['victim']!=seat for q in events);selfh=sum(q['owner']==q['victim']==seat for q in events);enemy_self=sum(q['owner']==q['victim']==1-seat for q in events);over=[sum(t>100 for t in c) for c in calls];valid=not any(over)
    lethal=[q for q in events if q['owner']==seat and q['victim']==1-seat and q['tick']>=a.tick-4]
    active=bool(valid and pts[seat]==100 and own_hp>0 and enemy_hp<=0 and lethal and not selfh and not enemy_self and not a.match.S.stormHits[1-seat])
    if own_hp<=0 and enemy_hp<=0:cause='simultaneous_zero_not_clean'
    elif pts[seat]==100 and active:cause='solo_active_projectile'
    elif pts[seat]==100 and a.match.S.stormHits[1-seat]:cause='enemy_storm_or_mixed_not_clean'
    elif pts[seat]==100 and enemy_self:cause='enemy_self_hit_or_mixed_not_clean'
    elif pts[seat]==100:cause='other_win_not_clean'
    elif a.match.S.stormHits[seat]:cause='own_storm_or_mixed'
    else:cause='loss_or_draw'
    end=xy(a.match.S.tanks[seat]);endcost=g.connect(end,goal);pre=[q for q in funnel if q['tick']>=60 and (first is None or q['tick']<first)];pre_frames=[q for q in frames if first is None or q['tick']<first];motion=motion_summary(frames,seat);pm=motion_summary(pre_frames,seat)
    facts=dict(index=row['index'],seat=seat,own=own,rival=opp,map_sha=row['map_sha'],terminal=a.terminal,tick=a.tick,state_sha=native_sha(a),score=float(pts[seat]),valid=valid,over100=over,peak=[max(c) for c in calls],own_emitted=emitted[seat],enemy_emitted=emitted[1-seat],own_hits=ownhits,self_hits=selfh,enemy_self_hits=enemy_self,storm=list(a.match.S.stormHits[:2]),terminal_hp=[own_hp,enemy_hp],clean_active_win=active,terminal_cause=cause,first_damage=first,fire_windows=sum(q['fire_window'] for q in funnel),preinjury_windows=sum(q['fire_window'] for q in pre),preinjury_requests=sum(q['requested'] for q in pre),preinjury_emitted=sum(q['emitted'][seat] for q in pre),preinjury_decisions=len(pre),motion=motion,pre_motion=pm,route_mode_decisions=route_mode,fixed_goal=goal,nearest_node_gain=dists[nodes[0]]-dists[nodes[-1]],node_changes=sum(x!=y for x,y in zip(nodes,nodes[1:])),strict_fixed_route_gain=None if startcost is None or endcost is None else startcost[1]-endcost[1],events=events)
    return facts,tape,funnel,frames
def run(part):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(OUT/'registration.json');assert reg['source']==identity() and reg['maps_sha']==digest(OUT/'maps.json')
    rows=read(OUT/'maps.json');graphs=[Graph(q['map']) for q in rows];keys=reg['keys'];compiler();folder=OUT/f'part{part}';folder.mkdir(exist_ok=False);persist=OUT/'persist';persist.mkdir(exist_ok=True)
    facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for idx,(i,seat,own,opp) in enumerate(keys):
            if idx%2!=part:continue
            s,t,f,frames=game(rows[i],graphs[i],seat,own,opp,oracle);d=folder/f'{i}-{seat}-{own}-{opp}';d.mkdir()
            p=d/'trace.json.gz'
            with gzip.open(p,'wt') as o:json.dump(dict(tape=t,funnel=f,frames=frames),o,separators=(',',':'))
            s.update(trace_sha=digest(p),source=identity(),registration_sha=digest(OUT/'registration.json'))
            dump(d/'report.json',s);facts.append(s)
            archive=persist/f'R133-{i}-{seat}-{own}-{opp}.tar.gz'
            with tarfile.open(archive,'w:gz') as tf:
                tf.add(d,arcname=d.name);tf.add(OUT/'registration.json',arcname='registration.json');tf.add(OUT/'maps.json',arcname='maps.json')
            print('R133',part,i,seat,own,opp,s['tick'],s['score'],s['own_hits'],s['clean_active_win'],s['preinjury_windows'],s['valid'],flush=True)
    dump(folder/'report.json',dict(source=identity(),registration_sha=digest(OUT/'registration.json'),facts=facts))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':register()
    else:run(int(sys.argv[1]))
