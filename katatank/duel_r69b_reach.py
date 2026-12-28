"""Bounded offline window reachability on fixed ordinary development tapes.
No responsive opponent simulation, no training data, no deployment policy.
All own movement actions use exact original V3; test fire only at certified root.
"""
import argparse,collections,hashlib,json,math,tempfile,time
from pathlib import Path
import numpy as np
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_provenance import identity,setup_id
from katatank.nn_features import ACTIONS,encode_public
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_safe_fire import point_segment
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
WIDTH=2;PROBE=4;HORIZON=24;TRAFFIC=300
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def jd(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False)
def write(p,x):p.write_text(jd(x))
def native(a):b,c=a.native_state_bytes();return H(b+bytes(c))
def segment_cross(a,b,c,d):
    # Conservative geometric crossing count for diagnostic rank only, not a
    # certificate or physical collision determination.
    def cross(p,q,r):return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    return cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0
def public(a,seat):
    o,c=a.observation(seat);m=o['self'];e=next(p for p in o['players'] if p['id']!=m['id'])
    dx,dy=e['x']-m['x'],e['y']-m['y'];d=math.hypot(dx,dy);heading=abs(math.remainder(math.atan2(dy,dx)-m['angle'],math.tau));enemy_heading=abs(math.remainder(math.atan2(-dy,-dx)-e['angle'],math.tau))
    walls=o['map']['walls'];wall=min((point_segment(m['x'],m['y'],w['x1'],w['y1'],w['x2'],w['y2']) for w in walls),default=1e6)
    crosses=sum(segment_cross((m['x'],m['y']),(e['x'],e['y']),(w['x1'],w['y1']),(w['x2'],w['y2'])) for w in walls)
    z=dict(tick=a.tick,distance=d,heading_error=heading,enemy_heading_error=enemy_heading,wall_distance=wall,wall_crossings=crosses,visible_players=len(o['players']),own_hp=m['hp'],enemy_hp=e['hp'],own_bullets=sum(b['ownerId']==m['id'] for b in o['bullets']),enemy_bullets=sum(b['ownerId']!=m['id'] for b in o['bullets']))
    # Rank only public game geometry. Penalize imminent visible incoming
    # trajectories, preserve space around walls. No outcome-dependent tuning.
    risk=0.
    for b in o['bullets']:
        if b['ownerId']==m['id']:continue
        vx,vy=b['vx'],b['vy'];rx,ry=m['x']-b['x'],m['y']-b['y'];den=max(vx*vx+vy*vy,1e-9);t=max(0.,min(.18,(rx*vx+ry*vy)/den))
        risk+=max(0.,30-math.hypot(rx-vx*t,ry-vy*t))
    rank=-abs(d-46)-45*heading+12*enemy_heading-8*max(0.,24-wall)-20*crosses-12*risk
    return o,c,z,rank
def source(w):
    rf=w/'r68-window-funnel/report.json';mf=rf.parent/'matches.jsonl';j=json.loads(rf.read_bytes());assert sha(mf)==j['rows_sha']
    hist=w/'r68-ordinary-96';reg=hist/'registration.json';con=hist/'conclusion.json';assert sha(reg)==j['registration_sha'] and sha(con)==j['conclusion_sha']
    rg=json.loads(reg.read_bytes());co=json.loads(con.read_bytes())
    old=w/'r64-original-spawn-pair/registration.json';mp=w/'private-fixtures/extra-dev-maps.json';assert sha(old)==rg['development_roster_sha'] and sha(mp)==json.loads(old.read_bytes())['map_sha']
    maps=load_maps(mp);rows=list(map(json.loads,mf.read_text().splitlines()));logs={}
    for model,rep in co['models'].items():
        p=hist/(model+'.jsonl');assert sha(p)==rep['source_log_sha'];logs[model]={ (x['map_sha256'],x['seat']):x for x in map(json.loads,p.read_text().splitlines())}
    return rows,maps,logs,hist,dict(funnel=sha(rf),matches=sha(mf),reg=sha(reg),conclusion=sha(con),maps=sha(mp),old_roster=sha(old))
def get_game(w,row,setting,logs,hist):
    model,geo,seat=row['model'],row['map'],row['seat'];orig=logs[model][(geo,seat)]
    p=hist/(model+'.jsonl.tapes')/(geo+'-'+str(seat)+'.json')
    assert row['valid'] and orig['outcome']!='invalid' and sha(p)==row['tape_sha']==orig['tape_file_sha256'] and setup_id(setting)==orig['setup_sha256']
    return json.loads(p.read_bytes()),orig
def capture(setting,tape,orig,seat,targets):
    a=new_arena(setting);states={};tr=hashlib.sha256()
    for i,(tick,acts) in enumerate(tape):
        assert tick==a.tick and not a.terminal
        if tick in targets:states[tick]=(i,a.clone())
        tr.update(jd(acts).encode()+b'\n');a.advance(acts)
    assert a.terminal and native(a)==orig['terminal_state_sha256'] and tr.hexdigest()==orig['trace_sha256']
    return states
def register(w,out):
    out.mkdir(exist_ok=False);rows,maps,logs,hist,refs=source(w);plan=[];missing=[]
    for mi,(geo,setting) in enumerate(maps):
        for seat in (0,1):
            # Fixed ordering from the existing report; not outcome selection.
            candidates=[r for r in rows if r['map']==geo and r['seat']==seat and r['valid']]
            if not candidates:
                missing.append(dict(index=mi,map=geo,seat=seat,reason='all six historical attempts invalid; no tape'));continue
            row=candidates[0];tape,orig=get_game(w,row,setting,logs,hist)
            dmg=row['first_own_damage']['decision_tick'];ticks=[60,TRAFFIC,max(60,dmg-96)]
            states=capture(setting,tape,orig,seat,set(ticks))
            rootinfo={}
            for name,tick in [('initial',60),('traffic',TRAFFIC),('approach',max(60,dmg-96))]:
                if tick not in states:continue
                i,ar=states[tick];o,c,z,_=public(ar,seat);enc=encode_public(o,c);rootinfo[name]=dict(index=i,root_state_sha=native(ar),public_sha=H(jd([o,c]).encode()),feature_sha=H(b''.join(np.asarray(x).tobytes() for x in enc)),mask_fire_ids=np.flatnonzero(enc[2]&FIRE).tolist(),**z)
            plan.append(dict(index=mi,map=geo,seat=seat,model=row['model'],tape_sha=row['tape_sha'],first_control_damage=dmg,wall_count=len(setting['map']['walls']),start_distance=math.hypot(setting['spawns'][0]['x']-setting['spawns'][1]['x'],setting['spawns'][0]['y']-setting['spawns'][1]['y']),anchors=rootinfo))
    doc=dict(source=identity(),refs=refs,keys=plan,missing=missing,scope='all 8 recorded ordinary maps and both seats where a complete tape exists; no training or heldout; traffic at tick300 and approach 96 frames before recorded first own injury; initial tick60 is geometry context only',method='original C native clones with actual opponent fixed recorded commands; own motion only exact legal hold actions, rank public geometry; each 4-frame step evaluates exact mask of top4 ranked children, beam width2; rank pruned children not checked, no exhaustive claim; stop on first certified preinjury window, first own injury/terminal, horizon24 or tape boundary. At first window test up to3 smallest legal fire indices, then no new fires and original own motion if exact legal else deterministic idle hold; fixed opponent throughout; no training labels from ordinary dev.')
    write(out/'registration.json',doc);print('REACH_REGISTERED',len(plan),len(missing),flush=True)
def move(ar,seat,idx,opp):
    b=ar.clone();joint=[None,None];joint[seat]=dict(ACTIONS[idx]);joint[1-seat]=opp;b.advance(joint);return b
def beam(ar,tape,i,seat):
    start_hp=ar.match.S.tanks[seat].hp
    enc=encode_public(*ar.observation(seat));init=([ ],ar,enc[2])
    current=[init];best=init;best_rank=-math.inf;stats=collections.Counter();found=None;timeline=[];t0=time.perf_counter()
    for depth in range(HORIZON):
        if i+depth>=len(tape):stats['tape_boundary']+=1;break
        children=[]
        for seq,node,mask in current:
            if node.terminal:stats['terminal_pruned']+=1;continue
            for j in np.flatnonzero(mask&~FIRE):
                j=int(j);b=move(node,seat,j,tape[i+depth][1][1-seat]);stats['native_children']+=1
                if b.terminal or b.match.S.tanks[seat].hp<start_hp:
                    stats['injured_or_terminal_pruned']+=1;continue
                oo,cc,z,score=public(b,seat);children.append((score,seq+[j],b,oo,cc,z))
        if not children:break
        # Distinct exact native states avoid duplicate beam slots. No hidden
        # information drives ranking; identity only for deduplication.
        children.sort(key=lambda x:(-x[0],x[1]));picked=[];seen=set()
        for ch in children:
            k=native(ch[2])
            if k in seen:continue
            seen.add(k);picked.append(ch)
            if len(picked)==PROBE:break
        nextbeam=[]
        for score,seq,b,o,c,z in picked:
            enc=encode_public(o,c);mask=enc[2];stats['mask_checked']+=1;fire=np.flatnonzero(mask&FIRE).tolist()
            timeline.append(dict(depth=depth+1,sequence=seq,root_sha=native(b),fire_ids=fire,rank=score,**z))
            entry=(seq,b,mask)
            if score>best_rank:best_rank=score;best=entry
            if fire and found is None:found=entry
            nextbeam.append(entry)
        if found is not None:break
        current=nextbeam[:WIDTH]
    return found,best,dict(stats),timeline,(time.perf_counter()-t0)*1000
def replay_prefix(ar,tape,i,seat,seq,oracle):
    a=ar.clone();events=[];steps=[]
    for offset,j in enumerate(seq):
        tick,acts=tape[i+offset];assert a.tick==tick and not a.terminal
        o,c,z,_=public(a,seat);enc=encode_public(o,c);assert enc[2][j] and not FIRE[j]
        joint=[None,None];joint[seat]=dict(ACTIONS[j]);joint[1-seat]=acts[1-seat]
        ev=oracle.step(a,joint);events+=ev
        steps.append(dict(tick=tick,action=j,public_sha=H(jd([o,c]).encode()),feature_sha=H(b''.join(np.asarray(x).tobytes() for x in enc)),legal_mask=enc[2].tolist(),after_state=native(a),events=ev))
    return a,steps,events
def fire_test(ar,tape,i,seat,j,oracle):
    a=ar.clone();own0=a.match.S.tanks[seat].hp;events=[];shots=0;steps=[];first_own=None;last_storm=a.match.S.stormHits[seat]
    for offset in range(i,len(tape)):
        if a.terminal:break
        tick,acts=tape[offset];assert a.tick==tick
        o,c,z,_=public(a,seat);enc=encode_public(o,c);mask=enc[2]
        if offset==i:choice=j;assert mask[choice] and FIRE[choice]
        else:
            base=ACTIONS.index(acts[seat]);idle=ACTIONS.index(dict(move=0,turn=0,fire=False))
            choice=base if mask[base] and not FIRE[base] else idle
            assert mask[choice] and not FIRE[choice]
        joint=[None,None];joint[seat]=dict(ACTIONS[choice]);joint[1-seat]=acts[1-seat]
        if offset==i:
            clone=a.clone();clock,n=physics(clone,joint,seat);shots+=n
        ev=oracle.step(a,joint);events+=ev
        if offset==i:assert clone.native_state_bytes()==a.native_state_bytes()
        if first_own is None and (any(e['victim']==seat for e in ev) or a.match.S.stormHits[seat]>last_storm or a.match.S.tanks[seat].hp<own0):first_own=tick
        steps.append(dict(tick=tick,action=choice,after_state=native(a),events=ev))
    scores=None
    if a.terminal:
        pts,_=a.scores();scores=[pts[k] for k in (0,1)]
    return dict(root_fire_action=j,request=1,emitted=shots,root_clock=clock,own_hits=sum(e['owner']==seat and e['victim']!=seat for e in events),self_hits=sum(e['owner']==seat and e['victim']==seat for e in events),enemy_hits=sum(e['owner']!=seat and e['victim']==seat for e in events),first_own_damage=first_own,terminal=a.terminal,terminal_unknown=not a.terminal,end_tick=a.tick,end_state_sha=native(a),scores=scores,steps=steps)
def run_one(w,out,idx):
    plan=json.loads((out/'registration.json').read_bytes());assert identity()==plan['source'];rows,maps,logs,hist,refs=source(w);assert refs==plan['refs']
    with tempfile.TemporaryDirectory() as td:
        oracle=Oracle(td)
        for key in [k for k in plan['keys'] if k['index']==idx]:
            seat=key['seat'];geo=key['map'];setting=dict(maps)[geo];row=next(r for r in rows if r['valid'] and r['map']==geo and r['seat']==seat and r['model']==key['model']);tape,orig=get_game(w,row,setting,logs,hist)
            wanted={a['tick'] for name,a in key['anchors'].items() if name!='initial'};states=capture(setting,tape,orig,seat,wanted)
            result=dict(key=key,stages=[])
            for name,r in key['anchors'].items():
                if name=='initial':continue
                i,ar=states[r['tick']];assert native(ar)==r['root_state_sha'] and i==r['index']
                found,best,stats,timeline,ms=beam(ar,tape,i,seat)
                seq,node,mask=found if found is not None else best
                replay,steps,events=replay_prefix(ar,tape,i,seat,seq,oracle);assert native(replay)==native(node)
                assert not any(e['victim']==seat for e in events) and replay.match.S.tanks[seat].hp==ar.match.S.tanks[seat].hp
                fo,fc,summary,_=public(replay,seat);fires=np.flatnonzero(encode_public(fo,fc)[2]&FIRE).tolist();assert fires==np.flatnonzero(mask&FIRE).tolist()
                assert i+len(seq)<len(tape) or not fires
                variants=[fire_test(replay,tape,i+len(seq),seat,j,oracle) for j in fires[:3]] if found is not None else []
                # Baseline for same number of decision frames, no counterfactual
                # actions were used to establish this original comparison.
                br=ar.clone();baseline_preinjury_windows=0;baseline_first_damage=None
                for offset in range(min(HORIZON,len(tape)-i)):
                    if br.terminal:break
                    bt,ba=tape[i+offset];assert bt==br.tick;en=encode_public(*br.observation(seat));baseline_preinjury_windows+=int(baseline_first_damage is None and (en[2]&FIRE).any())
                    ev=oracle.step(br,ba)
                    if baseline_first_damage is None and (any(e['victim']==seat for e in ev) or br.match.S.tanks[seat].hp<ar.match.S.tanks[seat].hp):baseline_first_damage=bt
                f=dict(stage=name,anchor=r,found_preinjury_window=found is not None,window=summary,window_fire_ids=fires,movement_sequence=seq,movement_steps=steps,beam_examined=timeline,search_stats=stats,offline_planning_ms=ms,baseline_preinjury_windows=baseline_preinjury_windows,baseline_first_damage=baseline_first_damage,variants=variants,scope='ordinary fixed tape diagnostics only; no training labels, future opponent commands inaccessible in deployment')
                result['stages'].append(f)
                print('REACH',idx,seat,name,'window',found is not None,'len',len(seq),'fire_ids',fires,'variants',[(v['emitted'],v['own_hits'],v['self_hits']) for v in variants],flush=True)
            write(out/f'{idx}-{seat}.json',result)
def aggregate(out):
    plan=json.loads((out/'registration.json').read_bytes());rows=[]
    for k in plan['keys']:
        p=out/f"{k['index']}-{k['seat']}.json";x=json.loads(p.read_bytes());assert x['key']==k;rows.append(dict(file=p.name,sha=sha(p),stages=[dict(stage=z['stage'],found=z['found_preinjury_window'],length=len(z['movement_sequence']),fire_ids=z['window_fire_ids'],variants=[{k:v[k] for k in ('emitted','own_hits','self_hits','terminal','terminal_unknown','scores','first_own_damage')} for v in z['variants']],start=z['anchor']['distance'],end=z['window']['distance'],baseline_preinjury_windows=z['baseline_preinjury_windows'],search_stats=z['search_stats']) for z in x['stages']]))
    stages=[z for x in rows for z in x['stages']];vs=[v for z in stages for v in z['variants']]
    write(out/'report.json',dict(registration_sha=sha(out/'registration.json'),keys=len(rows),missing=plan['missing'],stages=len(stages),found=sum(z['found'] for z in stages),by_stage={n:dict(total=sum(z['stage']==n for z in stages),found=sum(z['stage']==n and z['found'] for z in stages)) for n in ('traffic','approach')},variants=len(vs),emitted=sum(v['emitted'] for v in vs),hits=sum(v['own_hits'] for v in vs),self_hits=sum(v['self_hits'] for v in vs),unknown=sum(v['terminal_unknown'] for v in vs),rows=rows,scope='bounded retained fixed-command beam diagnostics, no training label use, no new responsive games or official strength'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run','aggregate'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--index',type=int);a=p.parse_args()
    if a.phase=='register':register(a.workspace,a.out)
    elif a.phase=='run':run_one(a.workspace,a.out,a.index)
    else:aggregate(a.out)
