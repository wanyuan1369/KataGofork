"""Seven complete R133 matched keys: original-C public contact opportunity audit.
No new games or training, no protected opponent execution.
"""
from katatank.duel_r133_course import BASE,OUT as R133,arena,Graph,geom,identity,read,dump,digest,sha,public_hint,route_action,FIRE,ACTIONS,encode_public,frame_motion,xy,dist,Oracle,native_sha
from katatank.duel_forward_cert import certifier,clipdist,zone_scale
from katatank.duel_flight_oracle import full_flight
from katatank.duel_safe_fire import point_segment
from pathlib import Path
from collections import Counter,defaultdict
import torch,numpy as np,math,json,gzip,tempfile
OUT=BASE/'r134-diagnosis'
def short_explain(o,c,act):
    """Exact short-cert boolean and first failure of source's quantified branch."""
    me=o['self'];enemy=next(q for q in o['players'] if q['id']!=me['id'])
    if any(b['ownerId']==me['id'] for b in o['bullets']):return False,'own_shell_lock'
    x,y,ang=me['x'],me['y'],me['angle'];ex,ey=enemy['x'],enemy['y'];s,ev,bv,av=me['moveSpeed'],enemy['moveSpeed'],me['bulletSpeed'],me['turnSpeed'];eps=.05
    D=math.hypot(ex-x,ey-y)
    if D<=32+eps:return False,'separation_le32'
    if D>112:return False,'short_range_gt112'
    z=o['zone'];t=o['tick']/60;rad=6.5 if me['tankType']=='heavy' else 5.
    m=o['map'];outline=m['outline'];walls=[(w['x1'],w['y1'],w['x2'],w['y2']) for w in m['walls']];rows=[];ccx,ccy=z['cx'],z['cy']
    for i,p in enumerate(outline):
        q=outline[(i+1)%len(outline)];xx,yy=p['x'],p['y'];u,v=q['x'],q['y'];dx,dy=u-xx,v-yy;l=math.hypot(dx,dy);nx,ny=-dy/l,dx/l
        if (ccx-xx)*nx+(ccy-yy)*ny<0:nx,ny=-nx,-ny
        rows.append((xx,yy,nx,ny));walls.append((xx,yy,u,v))
    near=lambda a,b:min(point_segment(a,b,*w) for w in walls)
    ec=near(ex,ey)
    def iz(a,b,sc):return min((a-(ccx+(u-ccx)*sc))*nx+(b-(ccy+(v-ccy)*sc))*ny for u,v,nx,ny in rows)
    pos=[(x,y,ang)]
    for j in range(4):
        px,py,theta=pos[-1];theta+=act.get('turn',0)*av/60
        pos.append((px+math.cos(theta)*s*act.get('move',0)/60,py+math.sin(theta)*s*act.get('move',0)/60,theta))
    clearance=[near(px,py) for px,py,_ in pos];bound=0;reason=''
    for f in range(1,17):
        ci=min(f,4);px,py,_=pos[ci];own=s*max(0,f-4)/60;op=ev*f/60
        if clearance[ci]<=16+own+eps:reason='own_wall_reachable';break
        if ec<=16+op+eps:reason='enemy_wall_reachable';break
        if math.hypot(px-ex,py-ey)<=32+op+own+eps:reason='push_reachable';break
        bound=f
    if bound<4:return False,'short_bound_lt4:'+reason
    for release in range(1,5):
        px,py,theta=pos[release];ux,uy=math.cos(theta),math.sin(theta);muzzle=(px+38*ux,py+38*uy);proved=False;fails=Counter()
        for f in range(release,min(bound,release+11)+1):
            age=f-release+1;end=(muzzle[0]+ux*bv*age/60,muzzle[1]+uy*bv*age/60)
            if min(math.dist(muzzle,(ex,ey)) if age==1 else float('inf'),math.dist(end,(ex,ey)))+ev*f/60>=16+rad-eps:
                fails['enemy_reachable_disk_not_inside_projectile_contact']+=1;continue
            sc=zone_scale(z,t+f/60)
            if min(iz(*end,sc),iz(px,py,sc))<=rad+eps or iz(ex,ey,sc)<=ev*f/60+eps:fails['zone_margin']+=1;continue
            if any(clipdist((px,py),end,*w)<=rad+eps for w in walls):fails['projectile_wall_or_barrel_sweep']+=1;continue
            proved=True;break
        if not proved:return False,'release'+str(release)+':'+','.join(sorted(fails)) if fails else 'release'+str(release)+':no_admissible_frames'
    return True,'short_certificate'
def geom_public(o):
    m=o['self'];e=next(q for q in o['players'] if q['id']!=m['id']);x,y=m['x'],m['y'];ex,ey=e['x'],e['y'];dx,dy=ex-x,ey-y;D=math.hypot(dx,dy);walls=[(w['x1'],w['y1'],w['x2'],w['y2']) for w in o['map']['walls']]
    def bearing(dx,dy,ang):return math.remainder(math.atan2(dy,dx)-ang,math.tau)
    return dict(own_xy=[x,y],enemy_xy=[ex,ey],distance=D,own_angle=m['angle'],enemy_angle=e['angle'],own_bearing=bearing(dx,dy,m['angle']),enemy_bearing=bearing(-dx,-dy,e['angle']),own_wall=min(point_segment(x,y,*w) for w in walls),enemy_wall=min(point_segment(ex,ey,*w) for w in walls),own_muzzle_gap=math.hypot(dx-38*math.cos(m['angle']),dy-38*math.sin(m['angle'])),enemy_muzzle_gap=math.hypot(-dx-38*math.cos(e['angle']),-dy-38*math.sin(e['angle'])),own_hp=m['hp'],enemy_hp=e['hp'],own_type=m['tankType'],enemy_type=e['tankType'],own_bullets=sum(b['ownerId']==m['id'] for b in o['bullets']),enemy_bullets=sum(b['ownerId']==e['id'] for b in o['bullets']))
def policy_detail(o,c,g,which):
    """Exact current public cert/mask; all short reasons independently compare."""
    pg=geom_public(o);lock=pg['own_bullets']>0;short=[];reasons=Counter();detail={}
    cert=certifier(o,c)
    for j in np.flatnonzero(FIRE):
        ok,reason=short_explain(o,c,ACTIONS[j]);assert ok==cert(ACTIONS[j]),(o['tick'],j,reason,pg)
        if ok:short.append(int(j))
        else:reasons[reason]+=1
        detail[int(j)]=reason
    long,span=full_flight(o,c) if not lock else (False,0)
    legal=encode_public(o,c)[2];expected=set(short)
    if long:expected.add(ACTIONS.index(dict(move=0,turn=0,fire=True)))
    assert set(np.flatnonzero(legal&FIRE))==expected
    a=public_hint(o,legal);b,ri=route_action(o,c,legal,g)
    return dict(**pg,short_ids=short,long_safe=long,long_oracle_frames=span,legal_fire_ids=sorted(expected),short_rejection_counts=dict(reasons),short_candidate_reasons=detail,long_rejection='own_shell_lock' if lock else 'long_oracle_rejected_no_claim_impossibility' if not long else None,contact_action=a,route_action=b,route_info=ri)
def replay(key,which,maps,graphs,oracle):
    rival,i,seat=key;row=maps[i];p=R133/f"part{0 if rival=='chase' else 1}"/f'{i}-{seat}-{which}-{rival}';r=read(p/'report.json');assert r['valid'] and r['terminal'] and digest(p/'trace.json.gz')==r['trace_sha']
    with gzip.open(p/'trace.json.gz','rt') as f:t=json.load(f)
    a=arena(row);states=[];events=[];detailrows=[];g=graphs[i];firstwindow=None;firstNear=None;firstfire=None;enemyfire=None
    for (tick,acts),rr in zip(t['tape'],t['funnel'],strict=True):
        assert tick==a.tick==rr['tick'];o,c=a.observation(seat);o2,c2=a.observation(1-seat);before=native_sha(a)
        if tick>=60:
            pg=geom_public(o);near=pg['distance']<=112
            if near and firstNear is None:firstNear=tick
            # For each actual historical battle root, keep state and true action.
            # Full short reason/long oracle only through first own damage/window
            # or near-contact; farther late-state reasons are not inferred.
            if r['first_damage'] is None or tick<=r['first_damage'] or near or rr['fire_window']:
                q=policy_detail(o,c,g,which);assert bool(q['legal_fire_ids'])==rr['fire_window'];assert q[which+'_action']==rr['actor_idx']
                detailrows.append(dict(tick=tick,state_sha=before,public_sha=sha(json.dumps([o,c],sort_keys=True,separators=(',',':')).encode()),actor_action=rr['actor_idx'],actual_joint=acts,fire_window=rr['fire_window'],requested=rr['requested'],emitted=rr['emitted'],events=rr['events'],hp_before=rr['hp_before'],hp_after=rr['hp_after'],**q))
            else:detailrows.append(dict(tick=tick,state_sha=before,public_sha=sha(json.dumps([o,c],sort_keys=True,separators=(',',':')).encode()),actor_action=rr['actor_idx'],actual_joint=acts,fire_window=rr['fire_window'],requested=rr['requested'],emitted=rr['emitted'],events=rr['events'],hp_before=rr['hp_before'],hp_after=rr['hp_after'],**pg))
            if rr['fire_window'] and firstwindow is None:firstwindow=tick
            if rr['emitted'][seat] and firstfire is None:firstfire=tick
            if rr['emitted'][1-seat] and enemyfire is None:enemyfire=tick
        states.append(dict(tick=tick,state_sha=before,joint=acts))
        ev=oracle.step(a,acts);events+=ev;assert ev==rr['events'] and native_sha(a)==rr['after_sha']
    assert a.terminal and native_sha(a)==r['state_sha'] and events==r['events']
    return dict(result=r,first_window=firstwindow,first_near112=firstNear,first_own_emission=firstfire,first_enemy_emission=enemyfire,states=states,rows=detailrows,trace_sha=r['trace_sha'])
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);OUT.mkdir(exist_ok=False);maps=read(R133/'maps.json');graphs=[Graph(q['map']) for q in maps];summary=read(R133/'summary.json')
    chosen=[(q['rival'],q['map'],q['seat']) for q in summary['paired'] if q['both_valid'] or any(q['clean_active'])];assert len(chosen)==7
    pairs=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for key in chosen:
            r,i,seat=key;a,b=[replay(key,which,maps,graphs,oracle) for which in ('contact','route')]
            aa={x['tick']:x for x in a['rows']};bb={x['tick']:x for x in b['rows']};first_div=None
            for x,y in zip(a['states'],b['states']):
                assert x['tick']==y['tick']
                if x['joint']!=y['joint']:
                    assert x['state_sha']==y['state_sha'],'earliest joint divergence prestate mismatch'
                    first_div=x['tick'];break
            shared=[tick for tick in aa.keys()&bb.keys() if aa[tick]['public_sha']==bb[tick]['public_sha']]
            def picked(q):
                r=q['result'];rows={x['tick']:x for x in q['rows']}
                times=sorted(set(x for t in (q['first_near112'],q['first_window'],q['first_own_emission'],q['first_enemy_emission'],r['first_damage']) if t is not None for x in (t-8,t-4,t,t+4) if x in rows))
                reasons=Counter()
                for x in q['rows']:
                    if r['first_damage'] is None or x['tick']<=r['first_damage']:
                        if not x['fire_window']:reasons.update(x.get('short_rejection_counts',{}))
                return dict(trace_sha=q['trace_sha'],score=r['score'],clean_active=r['clean_active_win'],terminal_hp=r['terminal_hp'],first_damage=r['first_damage'],first_near112=q['first_near112'],first_window=q['first_window'],first_own_emission=q['first_own_emission'],first_enemy_emission=q['first_enemy_emission'],window_and_exchange_detail=[rows[x] for x in times],strict_rejection_candidate_counts=dict(reasons),events=r['events'])
            comparison=dict(key=key,first_same_state_joint_divergence=first_div,shared_public_roots=len(shared),same_state_diff_contact=aa.get(first_div),same_state_diff_route=bb.get(first_div),contact=picked(a),route=picked(b),same_tick_contact_first_window_route=bb.get(a['first_window']),same_tick_route_first_window_contact=aa.get(b['first_window']))
            path=OUT/f'{r}-{i}-{seat}.json.gz'
            with gzip.open(path,'wt') as f:json.dump(dict(contact=a,route=b),f,separators=(',',':'))
            comparison['full_trace_sha']=digest(path);pairs.append(comparison);print(key,first_div,a['first_window'],b['first_window'],a['result']['first_damage'],b['result']['first_damage'],flush=True)
    dump(OUT/'report.json',dict(source=identity(),source_registration_sha=digest(R133/'registration.json'),source_summary_sha=digest(R133/'summary.json'),paired=pairs,scope='14 complete strictly valid R133 own-response natural tapes; no new branches or games, no training. Short certificate failure labels exact source predicate/check all 15 candidate bools, long oracle non-certificate is not physical impossibility. Same-state first joint action divergence and actual first-window geometry only; no causal proof beyond observed pair.'))
if __name__=='__main__':main()
