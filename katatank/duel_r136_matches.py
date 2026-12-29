"""R136 approved fixed 16 natural own-game responses; unchanged policy code."""
from katatank.duel_r133_course import *
from katatank.duel_r136_raw_rival import choose,action
from katatank.duel_r136_fixtures import fixture
import subprocess
OLD=BASE/'r133-course';REG=BASE/'r136-raw';OUT=REG/'matches'
POLICY='3d03f1dbd6aad00793462c088bdecc335b9f3f6c'
def game(row,g,seat,opp,oracle):
    a=arena(row);walls=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in row['map']['walls'])
    start=[xy(t) for t in a.match.S.tanks[:2]];goal=g.nearest(start[1-seat]);startcost=g.connect(start[seat],goal);dists=g.distances(goal)
    tape=[];funnel=[];events=[];frames=[];nodes=[g.nearest(start[seat])];first=None;calls=[[],[]];emitted=[0,0];route_mode=0;enemy_request_rows=0;enemy_raw_rows=0;enemy_outside_v3_rows=0;enemy_fire_v3_zero_rows=0
    while not a.terminal:
        acts=[None,None];tick=a.tick;infos={};ms=[0.,0.];actual_own=None;fire_window=False;enemy_info={}
        prehp=[float(t.hp) for t in a.match.S.tanks[:2]];storm=list(a.match.S.stormHits[:2])
        for i in (seat,1-seat):
            st=time.perf_counter_ns();o,c=a.observation(i)
            if tick<60:acts[i]={}
            else:
                en=encode_public(o,c);mask=en[2]
                if i==seat:
                    idx=public_hint(o,mask)
                    assert idx is not None and mask[idx];acts[i]=dict(ACTIONS[idx]);actual_own=idx;fire_window=bool((mask&FIRE).any());route_mode+=int(infos.get('mode')=='route')
                else:
                    if opp=='v3-opponent':acts[i]=graph_rival(o,c,mask,g);pr=dict(reason='fixed_v3_graph',used_raw=False)
                    else:acts[i],pr=choose(o,c,g,mask)
                    actual=action(acts[i]);fire=actual['fire']
                    exact=[j for j in range(7,len(ACTIONS)) if action(ACTIONS[j])==actual]
                    allowed=bool(exact and mask[exact[0]])
                    enemy_info=dict(raw_used=bool(pr.get('used_raw')),reason=pr.get('reason'),v3_fire_window=bool((mask&FIRE).any()),exact_grid_id=exact[0] if exact else None,exact_v3_allowed=allowed,actual_request=fire,raw_proof=pr if fire else None)
                    enemy_request_rows+=int(fire);enemy_raw_rows+=int(fire and pr.get('used_raw',False));enemy_outside_v3_rows+=int(fire and not allowed);enemy_fire_v3_zero_rows+=int(fire and not enemy_info['v3_fire_window'])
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
        tape.append([tick,acts]);funnel.append(dict(tick=tick,actor_idx=actual_own,ms=ms,fire_window=fire_window,requested=bool(acts[seat].get('fire',False)),emitted=em,events=ev,hp_before=prehp,hp_after=posthp,storm=list(a.match.S.stormHits[:2]),own_node=nodes[-1],own_xy=now,actor_route=infos,enemy_info=enemy_info,after_sha=native_sha(a)))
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
    facts=dict(index=row['index'],seat=seat,own='contact',rival=opp,map_sha=row['map_sha'],terminal=a.terminal,tick=a.tick,state_sha=native_sha(a),score=float(pts[seat]),valid=valid,over100=over,peak=[max(c) for c in calls],own_emitted=emitted[seat],enemy_emitted=emitted[1-seat],own_hits=ownhits,self_hits=selfh,enemy_self_hits=enemy_self,storm=list(a.match.S.stormHits[:2]),terminal_hp=[own_hp,enemy_hp],clean_active_win=active,terminal_cause=cause,first_damage=first,fire_windows=sum(q['fire_window'] for q in funnel),preinjury_windows=sum(q['fire_window'] for q in pre),preinjury_requests=sum(q['requested'] for q in pre),preinjury_emitted=sum(q['emitted'][seat] for q in pre),preinjury_decisions=len(pre),motion=motion,pre_motion=pm,route_mode_decisions=route_mode,fixed_goal=goal,nearest_node_gain=dists[nodes[0]]-dists[nodes[-1]],node_changes=sum(x!=y for x,y in zip(nodes,nodes[1:])),strict_fixed_route_gain=None if startcost is None or endcost is None else startcost[1]-endcost[1],events=events)
    # Actual damage origin and unilateral clean active classification.
    other=1-seat
    enemy_hits=sum(q['owner']==other and q['victim']==seat for q in events)
    enemy_lethal=[q for q in events if q['owner']==other and q['victim']==seat and q['tick']>=a.tick-4]
    enemy_active=bool(valid and pts[other]==100 and enemy_hp>0 and own_hp<=0 and enemy_lethal and not enemy_self and not selfh and not a.match.S.stormHits[seat])
    facts.update(enemy_hits=enemy_hits,enemy_clean_active_win=enemy_active,enemy_request_rows=enemy_request_rows,enemy_raw_request_rows=enemy_raw_rows,enemy_outside_v3_request_rows=enemy_outside_v3_rows,enemy_v3_zero_request_rows=enemy_fire_v3_zero_rows,enemy_raw_emitted=sum(q['emitted'][other] for q in funnel if q['enemy_info'].get('raw_used')),enemy_outside_v3_emitted=sum(q['emitted'][other] for q in funnel if q['enemy_info'].get('actual_request') and not q['enemy_info'].get('exact_v3_allowed')),enemy_v3_zero_emitted=sum(q['emitted'][other] for q in funnel if q['enemy_info'].get('actual_request') and not q['enemy_info'].get('v3_fire_window')),own_first_emission=min((q['tick'] for q in funnel if q['emitted'][seat]),default=None),enemy_first_emission=min((q['tick'] for q in funnel if q['emitted'][other]),default=None),own_first_hit=min((q['tick'] for q in events if q['owner']==seat and q['victim']==other),default=None),enemy_first_hit=min((q['tick'] for q in events if q['owner']==other and q['victim']==seat),default=None))
    return facts,tape,funnel,frames
def prewarm():
    """Actual single-process warm startup outside game clocks, no reused game."""
    st=time.perf_counter_ns();load();compiler()
    a=arena(fixture('positive'));g=Graph(a.match.raw_map if hasattr(a.match,'raw_map') else fixture('positive')['map'])
    for _ in range(15):a.advance([{},{}])
    o,c=a.observation(0);mask=encode_public(o,c)[2];choose(o,c,g,mask)
    return (time.perf_counter_ns()-st)/1e6
def run(part):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(REG/'registration.json')
    assert reg['source']['commit']==POLICY and reg['fixture_sha']==digest(REG/'fixture-report.json') and reg['old_r133_maps_sha']==digest(OLD/'maps.json') and reg['old_r133_registration_sha']==digest(OLD/'registration.json')
    # Original policy source bytes and all transitive modules are unchanged;
    # only this separate evaluation script is added to the frozen 3d03f1db.
    changed=subprocess.check_output(['git','diff','--name-only',POLICY,'HEAD'],text=True).splitlines();assert changed==['katatank/duel_r136_matches.py']
    rows=read(OLD/'maps.json');graphs=[Graph(q['map']) for q in rows]
    folder=OUT/f'part{part}';folder.mkdir(exist_ok=False,parents=True);persist=OUT/'persist';persist.mkdir(exist_ok=True)
    warm_ms=prewarm();dump(folder/'startup.json',dict(source=identity(),policy_commit=POLICY,warmup_ms=warm_ms,scope='single core setup before first game, actual game decision clocks independent; all game roots fresh'))
    facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for idx,(i,seat,opp) in enumerate(reg['keys']):
            # Equal matched-key distribution: both workers handle eight,
            # preserving all predetermined keys.
            if (idx//2)%2!=part:continue
            s,t,f,frames=game(rows[i],graphs[i],seat,opp,oracle);d=folder/f'{i}-{seat}-{opp}';d.mkdir()
            p=d/'trace.json.gz'
            with gzip.open(p,'wt') as o:json.dump(dict(tape=t,funnel=f,frames=frames),o,separators=(',',':'))
            s.update(trace_sha=digest(p),source=identity(),policy_commit=POLICY,registration_sha=digest(REG/'registration.json'));dump(d/'report.json',s);facts.append(s)
            archive=persist/f'R136-{i}-{seat}-{opp}.tar.gz'
            with tarfile.open(archive,'w:gz') as tf:
                tf.add(d,arcname=d.name);tf.add(REG/'registration.json',arcname='registration.json');tf.add(folder/'startup.json',arcname='startup.json')
            print('R136',part,i,seat,opp,s['tick'],s['score'],s['own_hits'],s['enemy_hits'],s['clean_active_win'],s['enemy_clean_active_win'],s['valid'],s['enemy_outside_v3_emitted'],flush=True)
    assert len(facts)==8
    dump(folder/'report.json',dict(source=identity(),policy_commit=POLICY,registration_sha=digest(REG/'registration.json'),facts=facts))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='prewarm':
        torch.set_num_threads(1);torch.set_num_interop_threads(1);print('single_core_warmup_ms',prewarm())
    else:run(int(sys.argv[1]))
