"""Finite virtual-game raw-response avoidance, never historical future actions."""
from katatank.duel_r136_raw_rival import choose,RESPONSE_ID
from katatank.duel_r133_course import BASE,Graph,arena,geom,identity,read,dump,digest,sha,Oracle,frame_motion,physics,native_sha,xy,load
from katatank.nn_features import encode_public,ACTIONS
from katatank.native_arena import action
from pathlib import Path
import torch,numpy as np,json,gzip,tempfile,time,math,collections
OUT=BASE/'r138-avoidance';SRC=BASE/'r136-raw';MAPS=BASE/'r133-course/maps.json'
FIRE=np.array([bool(q.get('fire')) for q in ACTIONS])
def hp(a):return [float(t.hp) for t in a.match.S.tanks[:2]]
def info(a,seat):
    o,c=a.observation(seat);m=o['self'];e=next(q for q in o['players'] if q['id']!=m['id']);walls=[(q['x1'],q['y1'],q['x2'],q['y2']) for q in o['map']['walls']]
    from katatank.duel_safe_fire import point_segment
    return dict(own_xy=[m['x'],m['y']],enemy_xy=[e['x'],e['y']],own_angle=m['angle'],enemy_angle=e['angle'],distance=math.hypot(e['x']-m['x'],e['y']-m['y']),own_wall=min(point_segment(m['x'],m['y'],*w) for w in walls),enemy_wall=min(point_segment(e['x'],e['y'],*w) for w in walls),own_hp=m['hp'],enemy_hp=e['hp'],own_shells=sum(b['ownerId']==m['id'] for b in o['bullets']),enemy_shells=sum(b['ownerId']==e['id'] for b in o['bullets']),public_sha=sha(json.dumps([o,c],sort_keys=True,separators=(',',':')).encode()))
def register():
    OUT.mkdir(exist_ok=False);(OUT/'roots').mkdir();rows=read(MAPS);regs=read(SRC/'registration.json')
    assert digest(MAPS)==regs['old_r133_maps_sha'];roots=[];selected=[];oracle=None
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for part in (0,1):
            report=read(SRC/f'matches/part{part}/report.json')
            for r in report['facts']:
                if r['rival']!='raw-opponent' or not r['valid'] or not r['enemy_clean_active_win'] or r['own_hits']!=0:continue
                i,seat=r['index'],r['seat'];p=SRC/f'matches/part{part}'/f'{i}-{seat}-raw-opponent'/'trace.json.gz';assert digest(p)==r['trace_sha'];first=r['first_damage'];ticks=[first-j for j in (12,8,4,0)]
                assert all(t>=60 and t%4==0 for t in ticks);selected.append(dict(map=i,seat=seat,first_damage_decision=first,trace_sha=r['trace_sha'],result_sha=digest(p.parent/'report.json'),original_first_enemy_emission=r['enemy_first_emission'],original_first_enemy_hit=r['enemy_first_hit']))
                with gzip.open(p,'rt') as o:t=json.load(o)
                a=arena(rows[i]);got=[];evs=[]
                for (tick,acts),q in zip(t['tape'],t['funnel'],strict=True):
                    assert tick==a.tick==q['tick'] and hp(a)==q['hp_before']
                    if tick in ticks:
                        k=f'{i}-{seat}-{tick}';fn=OUT/'roots'/(k+'.bin');b,ch=a.native_state_bytes();fn.write_bytes(b)
                        o,c=a.observation(seat);mask=encode_public(o,c)[2]
                        roots.append(dict(id=k,map=i,seat=seat,tick=tick,relative=tick-first,native_sha=native_sha(a),bin_sha=digest(fn),changes=list(ch),public=info(a,seat),original_actions=acts,original_own_index=q['actor_idx'],original_hp_after=q['hp_after'],original_events=q['events'],original_emitted=q['emitted'],original_window=q['fire_window'],legal_indices=np.flatnonzero(mask).tolist()))
                        got.append(tick)
                    ev=oracle.step(a,acts);evs+=ev
                    assert ev==q['events'] and hp(a)==q['hp_after'] and native_sha(a)==q['after_sha']
                assert a.terminal and native_sha(a)==r['state_sha'] and evs==r['events'] and got==ticks
    assert len(selected)==4 and len(roots)==16 and len({q['id'] for q in roots})==16
    dump(OUT/'roots.json',roots);dump(OUT/'registration.json',dict(source=identity(),maps_sha=digest(MAPS),raw_registration_sha=digest(SRC/'registration.json'),raw_summary_sha=digest(SRC/'matches/summary.json'),selected=selected,roots_sha=digest(OUT/'roots.json'),rival=RESPONSE_ID,scope='All 4 strictly valid raw enemy clean active victories, own 0 hits. Fixed first own damage decision tick and preceding −4/−8/−12. Reconstruct only past native root; new branch raw response recomputed from same public state before unknown own action, no old continuation. One-step all current actual V3 legal actions. Conditional full depth2 at −4 when injury root no safe action; if no safe complete path then full depth3 at −8, absorbing prior injury as failure (no healing loophole). Branch-local 4-frame original C, finite specific response, no universal proof/terminal wins/labels.'))
def restored(row,r):
    a=arena(row);p=OUT/'roots'/(r['id']+'.bin');assert digest(p)==r['bin_sha'];a.match.S=load().CMatchState.from_buffer_copy(p.read_bytes());a.match.changes_left=r['changes']
    assert a.tick==r['tick'] and native_sha(a)==r['native_sha'] and info(a,r['seat'])==r['public'];return a
def raw_response(a,seat,g):
    o,c=a.observation(1-seat);mask=encode_public(o,c)[2];resp,proof=choose(o,c,g,mask)
    return action(resp),dict(used_raw=proof.get('used_raw',False),reason=proof.get('reason'),enemy_v3_fire=bool((mask&FIRE).any()))
def one_step(a,seat,k,resp,oracle,walls,*,save_frame=False):
    b=a.clone();before=hp(b);storm=list(b.match.S.stormHits[:2]);acts=[None,None];acts[seat]=dict(ACTIONS[k]);acts[1-seat]=dict(resp)
    sh,frames=frame_motion(b,acts,walls);em=[]
    for i in (0,1):q=b.clone();_,n=physics(q,acts,i);assert q.native_state_bytes()==sh.native_state_bytes();em.append(n)
    events=oracle.step(b,acts);assert b.native_state_bytes()==sh.native_state_bytes()
    after=hp(b);newmask=None
    if not b.terminal:newmask=encode_public(*b.observation(seat))[2]
    own_damaged=after[seat]<before[seat] or b.match.S.stormHits[seat]>storm[seat] or any(q['victim']==seat for q in events)
    result=dict(action=int(k),response=resp,start_sha=native_sha(a),end_sha=native_sha(b),own_hp_before=before[seat],own_hp_after=after[seat],enemy_hp_before=before[1-seat],enemy_hp_after=after[1-seat],own_damaged=bool(own_damaged),own_self_hit=any(q['victim']==seat and q['owner']==seat for q in events),events=events,emitted=em,own_wall_projection_frames=sum(x['wall_projection'][seat]>1e-7 for x in frames),own_window_next=bool((newmask&FIRE).any()) if newmask is not None else None,next_legal_indices=np.flatnonzero(newmask).tolist() if newmask is not None else [],next_info=info(b,seat),terminal=b.terminal,tick=b.tick)
    if save_frame:result['frames']=frames
    return b,result
def shallow(root,row,g,oracle):
    a=restored(row,root);seat=root['seat'];walls=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in row['map']['walls']);o,c=a.observation(seat);mask=encode_public(o,c)[2];assert np.flatnonzero(mask).tolist()==root['legal_indices']
    resp,pr=raw_response(a,seat,g)
    assert resp==action(root['original_actions'][1-seat]),'deterministic raw historical response mismatch'
    rows=[]
    for k in np.flatnonzero(mask):
        before=native_sha(a);b,s=one_step(a,seat,int(k),resp,oracle,walls,save_frame=True);assert native_sha(a)==before
        if k==root['original_own_index']:
            assert hp(b)==root['original_hp_after'] and s['events']==root['original_events'] and s['emitted']==root['original_emitted']
            s['historical_action']=True
        else:s['historical_action']=False
        rows.append(s)
    safe=[q for q in rows if not q['own_damaged']]
    hist=next(q for q in rows if q['historical_action'])
    return dict(root=root['id'],map=root['map'],seat=seat,tick=root['tick'],relative=root['relative'],public=root['public'],raw_response=resp,raw_proof=pr,actions=rows,legal_count=len(rows),fire_count=int((mask&FIRE).sum()),safe_count=len(safe),safe_indices=[q['action'] for q in safe],safe_and_next_window=[q['action'] for q in safe if q['own_window_next']],historical_damage=hist['own_damaged'],historical_avoidance=bool(hist['own_damaged'] and safe),own_window_now=bool((mask&FIRE).any()))
def deep(root,row,g,oracle,depth):
    a=restored(row,root);seat=root['seat'];walls=tuple((w['x1'],w['y1'],w['x2'],w['y2']) for w in row['map']['walls'])
    records=[];survivors=[];cache={}
    def go(b,path,remaining):
        if remaining==0 or b.terminal:
            survivors.append(dict(path=path,state_sha=native_sha(b),terminal=b.terminal,own_hp=hp(b)[seat],enemy_hp=hp(b)[1-seat]));return
        o,c=b.observation(seat);mask=encode_public(o,c)[2];ps=info(b,1-seat)['public_sha']
        if ps not in cache:cache[ps]=raw_response(b,seat,g)
        resp,pr=cache[ps]
        for k in np.flatnonzero(mask):
            q,r=one_step(b,seat,int(k),resp,oracle,walls);r.update(path=path+[int(k)],raw_proof=pr,remaining=remaining);records.append(r)
            if not r['own_damaged']:go(q,r['path'],remaining-1)
    go(a,[],depth)
    return dict(root=root['id'],depth=depth,records=records,survived=len(survivors),survivors=survivors,raw_response_cache_keys=len(cache),scope='Only no-prior-injury paths expanded; transitions on all legal moves for surviving states; damage absorbs. One deterministic live raw response per current public state, not arbitrary minimax guarantee.')
def run(part):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);reg=read(OUT/'registration.json');assert reg['source']==identity() and reg['maps_sha']==digest(MAPS) and reg['roots_sha']==digest(OUT/'roots.json')
    rows=read(MAPS);gs=[Graph(q['map']) for q in rows];roots=read(OUT/'roots.json');folder=OUT/f'part{part}';folder.mkdir(exist_ok=False);facts=[];deeps=[]
    with tempfile.TemporaryDirectory() as tmp:
        oracle=Oracle(tmp)
        for ix,key in enumerate(reg['selected']):
            if ix%2!=part:continue
            i,seat=key['map'],key['seat'];rr=sorted([q for q in roots if (q['map'],q['seat'])==(i,seat)],key=lambda q:q['relative']);assert len(rr)==4
            results=[]
            for rt in rr:
                q=shallow(rt,rows[i],gs[i],oracle);dump(folder/(rt['id']+'.json'),q);facts.append(q);results.append(q);print('R138',part,rt['id'],q['legal_count'],q['safe_count'],q['historical_damage'],q['safe_and_next_window'],flush=True)
            injury=results[-1]
            if injury['safe_count']==0:
                q=deep(rr[-2],rows[i],gs[i],oracle,2);p=folder/(rr[-2]['id']+'-deep2.json.gz')
                with gzip.open(p,'wt') as f:json.dump(q,f,separators=(',',':'))
                deeps.append(dict(root=q['root'],depth=2,records=len(q['records']),survived=q['survived'],sha=digest(p)))
                if q['survived']==0:
                    q=deep(rr[-3],rows[i],gs[i],oracle,3);p=folder/(rr[-3]['id']+'-deep3.json.gz')
                    with gzip.open(p,'wt') as f:json.dump(q,f,separators=(',',':'))
                    deeps.append(dict(root=q['root'],depth=3,records=len(q['records']),survived=q['survived'],sha=digest(p)))
            else:deeps.append(dict(root=rr[-1]['id'],depth=1,skipped_deeper_reason='same injury root actual safer legal actions exist'))
    dump(folder/'report.json',dict(source=identity(),registration_sha=digest(OUT/'registration.json'),roots=[{k:v for k,v in q.items() if k!='actions'} for q in facts],deep=deeps))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='register':register()
    else:run(int(sys.argv[1]))
