"""Offline one-action counterfactual diagnostic. No training, no deployment.
After a single legal action substitution, replay the *recorded* subsequent
joint commands unchanged until the fixed local horizon. Opponent is not
adaptive here. Original full terminal and first projectile damage must agree.
"""
import argparse,hashlib,json,tempfile,collections
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_pool import sha,load_maps,new_arena
from katatank.duel_event_oracle import Oracle
from katatank.nn_model import build_model,forward
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.trajectory import model_fingerprint
from katatank.duel_provenance import identity
def native(ar):
    b,c=ar.native_state_bytes();return hashlib.sha256(b+bytes(c)).hexdigest()
def infer(model,ar,seat):
    o,c=ar.observation(seat);enc=encode_public(o,c)
    with torch.inference_mode():
        args=[torch.from_numpy(np.stack([x])) for x in enc]
        p,v,_=forward(model,*args);probs=torch.softmax(p[0,0],0).tolist()
        values=torch.softmax(v[0],-1).tolist()
    return o,enc[2],probs,values
def own_event(ev,seat):return [z for z in ev if z['victim']==seat and z['owner']!=seat]
def ownself(ev,seat):return sum(z['victim']==seat and z['owner']==seat for z in ev)
def replay_branch(oracle,ar,tape,start,end,seat,action_id):
    a=ar.clone();events=[];hp0=int(a.match.S.tanks[seat].hp);s0=int(a.match.S.stormHits[seat]);last_tick=a.tick
    for k in range(start,end):
        tick,moves=tape[k]
        if a.terminal:break
        # Divergent early terminal is not silently credited as surviving a full window.
        if a.tick!=tick:raise ValueError('fork time')
        acts=[dict(x) for x in moves]
        if k==start:acts[seat]=ACTIONS[action_id]
        events+=oracle.step(a,acts);last_tick=a.tick
    enemy=own_event(events,seat);first=min((e['tick'] for e in enemy),default=None)
    return dict(first_enemy_hit=first,enemy_hit_count=len(enemy),self_hit_count=ownself(events,seat),storm_damage=int(a.match.S.stormHits[seat])-s0,own_hp_start=hp0,own_hp_end=int(a.match.S.tanks[seat].hp),end_tick=last_tick,terminal=a.terminal,events=events)
def main(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);code=identity();root=Path(a.run);reg=json.load(open(root/'registration.json'));fd=json.load(open(root/'first-damage.json'))
    if code['dirty'] or FEATURE_SCHEMA!=reg['feature'] or code['fire_profile']!=reg['source']['fire_profile']:raise ValueError('feature guard')
    maps=dict(load_maps(a.maps));valid={}
    for arm in ('raw','processed'):
        valid[arm]={(z['map_sha256'],z['seat']):z for z in map(json.loads,open(root/(arm+'.jsonl'))) if z['outcome']!='invalid'}
    # Predeclare first four IN REGISTRATION ORDER with valid both seats in both arms.
    common=[x['map'] for x in reg['keys'] if all((x['map'],seat) in valid[arm] for arm in valid for seat in (0,1))][:4]
    if len(common)!=4:raise ValueError('common strata')
    out=Path(a.out);out.mkdir(exist_ok=False)
    plan=dict(source=code,registration_sha=sha(root/'registration.json'),first_damage_sha=sha(root/'first-damage.json'),maps_sha=sha(a.maps),raw_log_sha=sha(root/'raw.jsonl'),processed_log_sha=sha(root/'processed.jsonl'),four_maps=common,arms=['raw','processed'],seats=[0,1],scope='diagnostic only, no gradients, fixed opponent recorded actions, finite counterfactual not adaptive or deployable',window='12 decisions through actual first-hit decision, then 16 physical ticks after that decision; terminal clamp if tape ends earlier',action='all existing public-legal discrete actions with exact guard; replace only root seat action')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    with tempfile.TemporaryDirectory() as temp:
        oracle=Oracle(temp)
        for arm in ('raw','processed'):
            model=build_model('b2c16');p=Path(a.training)/(arm+'-weights.pt')
            if sha(p)!=reg['weights'][arm]['file_sha']:raise ValueError('weight')
            model.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'),strict=True);model.eval()
            if model_fingerprint(model)!=reg['weights'][arm]['fingerprint']:raise ValueError('fingerprint')
            log=(out/(arm+'.jsonl')).open('x',buffering=1)
            for g in common:
                for seat in (0,1):
                    z=valid[arm][g,seat];f=next(x for x in fd[arm]['rows'] if x['valid'] and x['map']==g and x['seat']==seat)
                    p=root/(arm+'.jsonl.tapes')/(g+'-'+str(seat)+'.json')
                    if sha(p)!=z['tape_file_sha256']:raise ValueError('tape')
                    tape=json.load(open(p));first=f['enemy_first'];first_idx=next(i for i,(tick,_) in enumerate(tape) if tick<=first<tick+4)
                    start=max(0,first_idx-11);end=min(len(tape),first_idx+5)
                    goal_tick=tape[end][0] if end<len(tape) else z['tick'];ar=new_arena(maps[g]);events=[];states={};windows={}
                    for i,(tick,moves) in enumerate(tape):
                        if ar.tick!=tick:raise ValueError('root replay')
                        if start<=i<=first_idx and tick>=60:states[i]=ar.clone()
                        events+=oracle.step(ar,moves)
                    if not ar.terminal or native(ar)!=z['terminal_state_sha256'] or events!=f['events'] or min(x['tick'] for x in own_event(events,seat))!=first:raise ValueError('actual replay mismatch')
                    for i,ar in states.items():
                        o,legal,prior,value=infer(model,ar,seat)
                        picked=int(np.argmax(prior));actual=tape[i][1][seat]
                        if ACTIONS[picked]!=actual:raise ValueError('actor decision mismatch')
                        seen=[b for b in o['bullets'] if b['ownerId']!=o['self']['id']]
                        fire=[int(q) for q in np.flatnonzero(legal) if ACTIONS[q].get('fire')]
                        alternatives=[]
                        base=replay_branch(oracle,ar,tape,i,end,seat,picked)
                        if base['first_enemy_hit']!=first:raise ValueError('fixed horizon misses original first hit')
                        for q in np.flatnonzero(legal):
                            q=int(q);r=replay_branch(oracle,ar,tape,i,end,seat,q)
                            # Additional leaf value describes observed successor, not an action-value estimate.
                            s=ar.clone();acts=[dict(x) for x in tape[i][1]];acts[seat]=ACTIONS[q];s.advance(acts)
                            leaf=None if s.terminal else infer(model,s,seat)[3]
                            avoided=r['first_enemy_hit'] is None and r['end_tick']>=goal_tick and r['own_hp_end']==r['own_hp_start'] and r['self_hit_count']==0 and r['storm_damage']==0
                            delay=r['first_enemy_hit'] is not None and r['first_enemy_hit']>first
                            alternatives.append(dict(action_id=q,action=ACTIONS[q],prior=prior[q],successor_public_value=leaf,strict_no_damage_to_window_end=avoided,delayed_first_enemy_hit=delay,**r))
                        windows[i]=dict(tick=ar.tick,actual_action_id=picked,legal_action_ids=[int(q) for q in np.flatnonzero(legal)],actual_policy_probability=prior[picked],state_public_value=value,visible_hostile_projectiles=seen,certified_fire_action_ids=fire,actual=base,alternatives=alternatives)
                    rec=dict(arm=arm,map=g,seat=seat,tape_sha=sha(p),actual_terminal_sha=z['terminal_state_sha256'],first_hit=first,horizon_end=goal_tick,windows=list(windows.values()),any_avoid=any(w['strict_no_damage_to_window_end'] for x in windows.values() for w in x['alternatives']),any_delay=any(w['delayed_first_enemy_hit'] for x in windows.values() for w in x['alternatives']))
                    print(json.dumps(rec,allow_nan=False),file=log,flush=True);print(arm,g[:8],seat,rec['any_avoid'],rec['any_delay'],flush=True)
            log.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('run','training','maps','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
