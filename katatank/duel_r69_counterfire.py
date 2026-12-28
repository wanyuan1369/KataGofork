"""Fixed-tape one-fire-bit retrospective diagnostic on all 71 complete R68 games.
Never a policy safety proof or responsive opponent evaluation. No training.
"""
import argparse,collections,ctypes as C,hashlib,json,math,tempfile
from pathlib import Path
import numpy as np
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_event_oracle import Oracle
from katatank.duel_provenance import identity,setup_id
from katatank.native_arena import action
from katatank.referee_build import load
from katatank.nn_features import encode_public,ACTIONS
from katatank.contract import legal_actions
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(p.read_bytes())
def jd(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False)
def native(a):b,c=a.native_state_bytes();return H(b+bytes(c))
def active(a):return {int(b.id):int(b.owner) for b in a.match.S.bullets if b.active}
def state(a):
    s=a.match.S
    return dict(tick=a.tick,hp=[int(s.tanks[i].hp) for i in (0,1)],alive=[bool(s.tanks[i].alive) for i in (0,1)],storm=[int(s.stormHits[i]) for i in (0,1)],terminal=a.terminal,state_sha=native(a),projectiles=active(a))
def step(a,acts,oracle,seat):
    if a.tick<60:return [],oracle.step(a,acts),[],[]
    shadow=a.clone();s=shadow.match.S;birth=[];drops=[];clocks=[]
    for i,raw in enumerate(acts):
        cmd=action(raw);tk=s.tanks[i];tk.mv,tk.tn,tk.fire=cmd['move'],cmd['turn'],int(cmd['fire'])
    for _ in range(4):
        if shadow.terminal:break
        tick=s.tick;lo=s.nextBulletId;before=[int(s.tanks[i].hp) for i in (0,1)];storm=[int(s.stormHits[i]) for i in (0,1)]
        t=s.tanks[seat]
        ck=dict(tick=tick,cooldown=int(t.cooldown),free_slots=int(t.maxBullets)-int(t.inFlight),pool_free=any(not b.active for b in s.bullets))
        load()._LIB.step_n_frames(C.byref(s),1)
        fresh={int(b.id):int(b.owner) for b in s.bullets if lo<=b.id<s.nextBulletId and (b.active or b.age>0 or b.r>0)}
        assert set(fresh)==set(range(lo,s.nextBulletId))
        birth.extend(dict(tick=tick,id=k,owner=v) for k,v in sorted(fresh.items()))
        ck['emitted']=sum(v==seat for v in fresh.values());clocks.append(ck)
        for i in (0,1):
            if before[i]>s.tanks[i].hp or s.stormHits[i]>storm[i]:drops.append(dict(tick=tick,seat=i,hp_before=before[i],hp_after=int(s.tanks[i].hp),storm_delta=int(s.stormHits[i])-storm[i]))
    ev=oracle.step(a,acts);assert shadow.native_state_bytes()==a.native_state_bytes()
    return birth,ev,drops,clocks
def source(w):
    rf=w/'r68-window-funnel/report.json';mf=rf.parent/'matches.jsonl';rj=json.loads(rf.read_bytes());assert sha(mf)==rj['rows_sha']
    hist=w/'r68-ordinary-96';con=hist/'conclusion.json';reg=hist/'registration.json'
    assert sha(con)==rj['conclusion_sha'] and sha(reg)==rj['registration_sha']
    cj=json.loads(con.read_bytes());rg=json.loads(reg.read_bytes());orig=w/'r64-original-spawn-pair/registration.json';assert sha(orig)==rg['development_roster_sha']
    mp=w/'private-fixtures/extra-dev-maps.json';assert sha(mp)==json.loads(orig.read_bytes())['map_sha']
    maps=dict(load_maps(mp));games=[];origrows={}
    for model,m in cj['models'].items():
        p=hist/(model+'.jsonl');assert sha(p)==m['source_log_sha']
        for j in map(json.loads,p.read_text().splitlines()):origrows[(model,j['map_sha256'],j['seat'])]=j
    records=list(map(json.loads,mf.read_text().splitlines()));assert len(records)==96 and len(origrows)==96
    for row in records:
        key=row['model'],row['map'],row['seat'];o=origrows[key]
        if not row['valid']:assert o['outcome']=='invalid';continue
        assert row['tape_sha']==o['tape_file_sha256'] and row['terminal_sha']==o['terminal_state_sha256'] and row['model_sha']==o['model_sha256'] and o['source']==rg['source'] and o['opponent']==rg['opponent'] and not o['native_fallback_frames']
        p=hist/(row['model']+'.jsonl.tapes')/(row['map']+'-'+str(row['seat'])+'.json');assert sha(p)==row['tape_sha']
        setting=maps[row['map']];assert setup_id(setting)==o['setup_sha256']
        games.append((row,o,p,setting))
    assert len(games)==71
    return games,dict(funnel_report_sha=sha(rf),funnel_matches_sha=sha(mf),conclusion_sha=sha(con),registration_sha=sha(reg),maps_sha=sha(mp))
def baseline(game,oracle,levels=True):
    row,o,p,r=game;seat=row['seat'];tape=json.loads(p.read_bytes());a=new_arena(r);tr=hashlib.sha256()
    first=None;first_idx=None;initial=None;last=None;closest=None;timeline={};allbirth=[];allev=[];alldrops=[];snapshots={}
    for i,(tick,acts) in enumerate(tape):
        assert tick==a.tick and not a.terminal
        timeline[tick]=state(a)
        if tick>=60 and first is None:
            obs,c=a.observation(seat);me=obs['self'];e=next(x for x in obs['players'] if x['id']!=me['id'])
            d=math.hypot(e['x']-me['x'],e['y']-me['y'])
            snap=(i,a.clone(),d)
            if initial is None:initial=snap
            last=snap
            if closest is None or d<closest[2]:closest=snap
        tr.update(jd(acts).encode()+b'\n')
        birth,ev,drop,_=step(a,acts,oracle,seat);allbirth+=birth;allev+=ev;alldrops+=drop
        hurt=[(x['tick'],'projectile') for x in ev if x['victim']==seat]+[(x['tick'],'storm') for x in drop if x['seat']==seat and x['storm_delta']]
        if first is None and hurt:first=min(hurt);first_idx=i
    timeline[a.tick]=state(a)
    assert a.terminal and native(a)==row['terminal_sha'] and tr.hexdigest()==o['trace_sha256'] and a.tick==o['tick']
    pts,_=a.scores();assert [pts[i] for i in (0,1)]==o['scores']
    assert first_idx is not None and tape[first_idx][0]==row['first_own_damage']['decision_tick']
    anchors={}
    for tag,x in [('first-battle',initial),('closest-pre-own-damage',closest),('last-pre-own-damage',last)]:
        assert x is not None
        i,ar,d=x
        if i not in anchors:anchors[i]=[ar,d,[]]
        anchors[i][2].append(tag)
    roots=[]
    for i,(ar,d,tags) in sorted(anchors.items()):
        obs,c=ar.observation(seat);enc=encode_public(obs,c);mask=enc[2];old=tape[i][1][seat];cand=dict(old,fire=True)
        j=ACTIONS.index(cand) if cand in ACTIONS else None
        roots.append(dict(model=row['model'],map=row['map'],seat=seat,model_sha=row['model_sha'],tape_sha=row['tape_sha'],decision_index=i,tick=ar.tick,tags=tags,root_state_sha=native(ar),public_sha=H(jd([obs,c]).encode()),feature_sha=H(b''.join(np.asarray(x).tobytes() for x in enc)),distance=d,heading_error=abs(math.remainder(math.atan2(next(x for x in obs['players'] if x['id']!=obs['self']['id'])['y']-obs['self']['y'],next(x for x in obs['players'] if x['id']!=obs['self']['id'])['x']-obs['self']['x'])-obs['self']['angle'],math.tau)),original_action=old,fire_variant=cand,fire_mask_ids=np.flatnonzero(mask&FIRE).tolist(),variant_certified=(bool(mask[j]) if j is not None else None),old_active_projectiles=active(ar),first_control_damage_tick=first[0],first_control_damage_kind=first[1],control_terminal_sha=row['terminal_sha']))
    return roots,anchors,tape,dict(terminal=timeline[a.tick],scores=o['scores'],timeline=timeline,births=allbirth,events=allev,drops=alldrops)
def register(w,out):
    out.mkdir(exist_ok=False);games,refs=source(w);code=identity();assert not code['dirty'] and code['fire_profile']=='locked-flight-2p-v3'
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        oracle=Oracle(td)
        for game in games:
            roots,*_=baseline(game,oracle);rows+=roots
    path=out/'roots.jsonl';path.write_text(''.join(jd(r)+'\n' for r in rows))
    doc=dict(source=code,**refs,scope='no changed trajectory computed at registration; all 71 valid games, initial battle and closest/last decision before first own injury incl injury-leading decision, ties earliest, dedup per game by decision index',games=71,invalid_no_tape=25,root_count=len(rows),roots_sha=sha(path),unique_state_tape_roots=len({(x['tape_sha'],x['seat'],x['decision_index'],x['root_state_sha']) for x in rows}),selection='before counterfactual results, no map/seat outcome selection',counterfactual='single fire bit, identical actual own motion and all subsequent own/opponent recorded joint actions until original tape ends or new terminal, no invented future; fixed-trajectory not responsive opponent/safety proof')
    (out/'registration.json').write_text(json.dumps(doc,indent=2));print('R69_REGISTERED',len(rows),doc['unique_state_tape_roots'],flush=True)
def classify(added,hit,selfhit,active_new,terminal,end):
    if not added:return 'request-no-spawn'
    if selfhit:return 'observed-new-self-hit'
    if active_new:return 'terminal-truncated-active' if terminal else 'tape-boundary-active-unknown'
    if hit:return 'resolved-fixed-trace-hit-no-new-self'
    return 'resolved-fixed-trace-no-hit-no-new-self'
def probe(root,ar,tape,control,oracle,seat):
    idx=root['decision_index'];old=root['original_action'];cand=root['fire_variant'];prefixids={int(k) for k in active(ar)}
    if old.get('fire'):return dict(root=root,classification='original-already-requested',intervention=False)
    obs,c=ar.observation(seat)
    if cand not in ACTIONS or cand not in legal_actions(obs):return dict(root=root,classification='not-base-discrete-action',intervention=False)
    assert not root['variant_certified'],'expected preinjury no legal window in R68; registration inconsistent'
    cf=ar.clone();added=[];births=[];events=[];drops=[];clock=[];end_reason=None
    for j in range(idx,len(tape)):
        tick,acts=tape[j]
        if cf.terminal:end_reason='counterfactual-terminal';break
        assert tick==cf.tick
        if j==idx:acts=list(acts);acts[seat]=cand
        b,e,d,cl=step(cf,acts,oracle,seat);births+=b;events+=e;drops+=d
        if j==idx:
            added=[v['id'] for v in b if v['owner']==seat];clock=cl
        if cf.terminal:end_reason='counterfactual-terminal';break
    if end_reason is None:end_reason='original-tape-boundary-nonterminal'
    addedset=set(added);hits=[e for e in events if e['projectile_id'] in addedset and e['owner']==seat and e['victim']!=seat];selfhits=[e for e in events if e['projectile_id'] in addedset and e['owner']==seat and e['victim']==seat]
    live=sorted(addedset&set(active(cf)));kind=classify(added,hits,selfhits,live,cf.terminal,end_reason)
    baseline_events=[e for e in control['events'] if e['tick']>=root['tick']]
    # Prefix old projectile IDs remain identical across arms. All later IDs are
    # branch-local; do not match IDs shifted by the inserted shot.
    def part(events,ids):return [e for e in events if e['projectile_id'] in ids]
    def injury(events,drops,seat):
        x=[(e['tick'],'projectile') for e in events if e['victim']==seat]+[(d['tick'],'storm') for d in drops if d['seat']==seat and d['storm_delta']]
        return min(x) if x else None
    baseline_drops=[d for d in control['drops'] if d['tick']>=root['tick']]
    scores=None
    if cf.terminal:
        pts,_=cf.scores();scores=[pts[i] for i in (0,1)]
    return dict(root=root,intervention=True,classification=kind,same_motion=True,new_projectiles=[v for v in births if v['id'] in addedset],root_clock=clock,new_active_at_end=live,new_hit_events=hits,new_self_events=selfhits,control_old_projectile_events=part(baseline_events,prefixids),counterfactual_old_projectile_events=part(events,prefixids),control_later_events=[e for e in baseline_events if e['projectile_id'] not in prefixids],counterfactual_later_events=[e for e in events if e['projectile_id'] not in prefixids|addedset],control_first_own_after_root=injury(baseline_events,baseline_drops,seat),counterfactual_first_own_after_root=injury(events,drops,seat),control_first_enemy_after_root=injury(baseline_events,baseline_drops,1-seat),counterfactual_first_enemy_after_root=injury(events,drops,1-seat),control_terminal=control['terminal'],control_scores=control['scores'],counterfactual_end=state(cf),counterfactual_scores=scores,control_at_same_decision_tick=control['timeline'].get(cf.tick),end_reason=end_reason,terminal_unknown=not cf.terminal,scope='new shot causal attribution only by branch-local birth ID; subsequent enemy/own commands frozen not responsive; no universal safety conclusion')
def run(w,out):
    regp=out/'registration.json';reg=json.loads(regp.read_bytes());rootsfile=out/'roots.jsonl';assert sha(rootsfile)==reg['roots_sha'];games,refs=source(w)
    assert identity()==reg['source'] and all(reg[k]==v for k,v in refs.items())
    registered=list(map(json.loads,rootsfile.read_text().splitlines()));cursor=0;results=[];key_cache={}
    with tempfile.TemporaryDirectory() as td:
        oracle=Oracle(td)
        for game in games:
            roots,anchors,tape,ctrl=baseline(game,oracle)
            assert [jd(x) for x in roots]==[jd(x) for x in registered[cursor:cursor+len(roots)]]
            cursor+=len(roots)
            for root in roots:
                i=root['decision_index'];key=(root['tape_sha'],root['seat'],i,root['root_state_sha'])
                if key in key_cache:
                    result={**key_cache[key],'root':root,'duplicate_exact_fixed_trace':True}
                else:
                    result=probe(root,anchors[i][0],tape,ctrl,oracle,root['seat']);key_cache[key]=result
                    result['duplicate_exact_fixed_trace']=False
                results.append(result)
            print('GAME',game[0]['model'],game[0]['map'][:10],game[0]['seat'],len(roots),flush=True)
    assert cursor==len(registered)==len(results)
    rp=out/'results.jsonl';rp.write_text(''.join(jd(x)+'\n' for x in results))
    cl=collections.Counter(x['classification'] for x in results);u=collections.Counter(x['classification'] for x in key_cache.values())
    doc=dict(source=identity(),registration_sha=sha(regp),roots_sha=sha(rootsfile),results_sha=sha(rp),games=71,roots=len(results),unique_fixed_traces=len(key_cache),classes=dict(cl),unique_classes=dict(u),terminal_unknown=sum(bool(x.get('terminal_unknown')) for x in results),new_self_roots=sum(bool(x.get('new_self_events')) for x in results),new_hit_roots=sum(bool(x.get('new_hit_events')) for x in results),scope='all retained games, retrospective one fire bit, no responsive opponent, no deployment safety/strength conclusion; nonterminal beyond tape unknown, no extrapolation')
    (out/'report.json').write_text(json.dumps(doc,indent=2));print('R69_COUNTERFIRE_OK',doc,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    (register if a.phase=='register' else run)(a.workspace,a.out)
