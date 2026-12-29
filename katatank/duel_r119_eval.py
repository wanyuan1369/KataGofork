"""True public pure NN versus fixed own safe response, no privileged actor."""
from katatank.duel_r119_fit import *
from katatank.duel_r118_joint import arena,native_sha
from katatank.duel_r109_safe_rival import safe_rival,RESPONSE_ID
from katatank.nn_features import encode_public
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.duel_flight_oracle import compiler
def model_for(arm):
    if arm=='initial':return CK,FP
    r=read(OUT/arm/'report.json');assert r['registration_sha']==digest(OUT/'registration.json');p=OUT/arm/'trained.ckpt';assert digest(p)==r['trained_sha'];return p,r['final_fp']
def matchup(row,seat,m,orc):
    a=arena(row);tape=[];funnel=[];events=[];first=None;shots=0;timed=[]
    while not a.terminal:
        acts=[None,None];ms=[0.,0.];pool=[]
        tick=a.tick
        for s in (0,1):
            st=time.perf_counter_ns();obs,conf=a.observation(s)
            if s==seat:
                en=encode_public(obs,conf)
                with torch.inference_mode():lo=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])[0][0,0].numpy()
                ix=int(lo.argmax());assert en[2][ix]
                acts[s]=dict(ACTIONS[ix]);pool=np.flatnonzero(en[2]&FIRE).tolist() if tick>=60 else []
            else:acts[s]=safe_rival(obs,conf)
            ms[s]=(time.perf_counter_ns()-st)/1e6
        hp=float(a.match.S.tanks[seat].hp);storm=int(a.match.S.stormHits[seat]);em=0
        if tick>=60:
            shadow=a.clone();_,em=physics(shadow,acts,seat)
        ev=orc.step(a,acts);events+=ev
        if tick>=60:assert shadow.native_state_bytes()==a.native_state_bytes()
        hp2=float(a.match.S.tanks[seat].hp)
        if first is None and (hp2<hp or a.match.S.stormHits[seat]>storm or any(x['victim']==seat for x in ev)):first=tick
        shots+=em;timed.append(ms)
        tape.append([tick,acts]);funnel.append(dict(tick=tick,action=ix,legal_fire=pool,request=bool(FIRE[ix]),emitted=em,ms=ms,hp_before=hp,hp_after=hp2,events=ev,after_sha=native_sha(a)))
    points,_=a.scores();own=sum(x['owner']==seat and x['victim']!=seat for x in events);self_hit=sum(x['owner']==seat and x['victim']==seat for x in events);enemy_self=sum(x['owner']!=seat and x['owner']==x['victim'] for x in events)
    x=np.array(timed);timeouts=[int(sum(v>100 for v in x[:,s])) for s in (seat,1-seat)];valid=not any(timeouts)
    return dict(index=row['index'],seat=seat,map=row['map_sha256'],score=float(points[seat]),tick=a.tick,terminal_sha=native_sha(a),shots=shots,hits=own,self_hits=self_hit,enemy_self_hits=enemy_self,active_clean_win=bool(points[seat]==100 and own and not enemy_self and not a.match.S.stormHits[1-seat]),valid=valid,timeouts_actor_rival=timeouts,peak_actor_rival=[float(x[:,s].max()) for s in (seat,1-seat)],first_damage=first,fire_windows=sum(bool(r['legal_fire']) for r in funnel),pre_damage_windows=sum(bool(r['legal_fire']) for r in funnel if first is None or r['tick']<first),requests=sum(r['request'] for r in funnel),events=events,storm=list(a.match.S.stormHits[:2])),tape,funnel
def recover(row,seat,tape,funnel,orc):
    a=arena(row);events=[];first=None
    for (tick,acts),r in zip(tape,funnel,strict=True):
        assert tick==a.tick==r['tick'];hp=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat]
        ev=orc.step(a,acts);events+=ev
        assert ev==r['events'] and native_sha(a)==r['after_sha'] and a.match.S.tanks[seat].hp==r['hp_after'] and hp==r['hp_before']
        if first is None and (a.match.S.tanks[seat].hp<hp or a.match.S.stormHits[seat]>storm or any(x['victim']==seat for x in ev)):first=tick
    assert a.terminal
    points,_=a.scores();own=sum(x['owner']==seat and x['victim']!=seat for x in events);self_hit=sum(x['owner']==seat and x['victim']==seat for x in events);enemy_self=sum(x['owner']!=seat and x['owner']==x['victim'] for x in events)
    x=np.array([r['ms'] for r in funnel]);timeouts=[int(sum(v>100 for v in x[:,s])) for s in (seat,1-seat)]
    return dict(index=row['index'],seat=seat,map=row['map_sha256'],score=float(points[seat]),tick=a.tick,terminal_sha=native_sha(a),shots=sum(r['emitted'] for r in funnel),hits=own,self_hits=self_hit,enemy_self_hits=enemy_self,active_clean_win=bool(points[seat]==100 and own and not enemy_self and not a.match.S.stormHits[1-seat]),valid=not any(timeouts),timeouts_actor_rival=timeouts,peak_actor_rival=[float(x[:,s].max()) for s in (seat,1-seat)],first_damage=first,fire_windows=sum(bool(r['legal_fire']) for r in funnel),pre_damage_windows=sum(bool(r['legal_fire']) for r in funnel if first is None or r['tick']<first),requests=sum(r['request'] for r in funnel),events=events,storm=list(a.match.S.stormHits[:2]))
def run(arm):
    assert arm in ('initial','pvt','paired');reg=read(OUT/'registration.json');assert digest(OUT/'holdouts.json')==reg['holdouts_sha']
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out=OUT/'eval'/arm;out.mkdir(exist_ok=True,parents=True)
    p,fp=model_for(arm);st=time.perf_counter_ns();compiler();compile_ms=(time.perf_counter_ns()-st)/1e6
    st=time.perf_counter_ns();m=load_checkpoint(p,expected_file_sha256=digest(p)).model.eval();load_ms=(time.perf_counter_ns()-st)/1e6
    assert model_fingerprint(m)==fp;facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        orc=Oracle(tmp)
        for row in read(OUT/'holdouts.json'):
            for seat in (0,1):
                k=f"{row['index']}-{seat}"
                tape_path=out/(k+'-tape.json');funnel_path=out/(k+'-funnel.json');old=identity()
                if tape_path.exists() or funnel_path.exists():
                    assert k=='0-0' and arm in ('initial','pvt') and not (out/(k+'-result.json')).exists(),'only known first serialization failures allowed'
                    tape=read(tape_path);funnel=read(funnel_path);stat=recover(row,seat,tape,funnel,orc)
                    import subprocess
                    old.update(commit='284d1111'+subprocess.check_output(['git','rev-parse','284d1111'],text=True).strip()[8:],tree=subprocess.check_output(['git','rev-parse','284d1111^{tree}'],text=True).strip())
                    stat['recovered_original_timing_without_rerun']=True
                else:
                    stat,tape,funnel=matchup(row,seat,m,orc)
                    dump(tape_path,tape);dump(funnel_path,funnel)
                stat.update(tape_sha=digest(tape_path),funnel_sha=digest(funnel_path),model_sha=digest(p),model_fp=fp,source=old)
                dump(out/(k+'-result.json'),stat);facts.append(stat);print(arm,k,stat['score'],stat['shots'],stat['hits'],stat['valid'],flush=True)
    assert len(facts)==8
    dump(out/'report.json',dict(arm=arm,registration_sha=digest(OUT/'registration.json'),map_sha=digest(OUT/'holdouts.json'),model_sha=digest(p),model_fp=fp,rival=RESPONSE_ID,load_ms=load_ms,compile_ms=compile_ms,scope='strict local two clocks >100ms invalid; no arena container parity; no Baby',facts=facts))
if __name__=='__main__':
    import sys;run(sys.argv[1])
