"""Summarize free/public observations from full private, verified sparring tapes.
Counts HP, motion, ammunition and zone observations without assigning causes or
declaring a shot missed purely because there wasn't immediate damage.
"""
import argparse,collections,hashlib,json,math
from ctypes import byref
from katatank.native_arena import action
from katatank.referee_build import load
from pathlib import Path
from katatank.duel_2p_train import load_maps,new_arena
def digest(s):return hashlib.sha256(s).hexdigest()
def replay(row,rec):
    fact=rec['match'];hero=fact['seat'];a=new_arena(row);front=None;log=[]
    rotate=collections.Counter();fire=collections.Counter();moves=collections.Counter();stationary=outside=damage=inflicted=postprep=0;one=0;fired=[0,0];unattributed=0;public_drops=[0,0]
    trace=hashlib.sha256()
    for tick,acts in rec['tape']:
        if a.tick!=tick or a.terminal:raise ValueError('bad tick')
        trace.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n')
        o,_=a.observation(hero);x=o['self'];y=next(k for k in o['players'] if k['id']!=x['id']);x0,y0=x['x'],x['y'];hp=x['hp'];target_hp=y['hp']
        if tick>=60:
            postprep+=1;move=acts[hero];rotate[str(move.get('turn',0))]+=1;fire[str(bool(move.get('fire',False)))]+=1;moves[str(move.get('move',0))]+=1
            outside+=int(x['outsideSeconds']>0);one+=int(x['hp']==1)
        if tick>=60:
            # Diagnostic ONLY: clone the unmodified referee and use one-frame
            # calls; prove byte equality with the normal four-frame code below.
            shadow=a.clone();S=shadow.match.S
            for i,m in enumerate(acts):
                cmd=action(m);tank=S.tanks[i];tank.mv,tank.tn,tank.fire=cmd['move'],cmd['turn'],int(cmd['fire'])
            for _ in range(4):
                if shadow.terminal:break
                first=S.nextBulletId;oldhp=[S.tanks[i].hp for i in range(2)]
                load()._LIB.step_n_frames(byref(S),1)
                fresh={b.id:b.owner for b in S.bullets if first<=b.id<S.nextBulletId and (b.active or b.age>0 or b.r>0)}
                unknown=set(range(first,S.nextBulletId))-set(fresh);unattributed+=len(unknown)
                for owner in fresh.values():fired[owner]+=1
                for i in range(2):public_drops[i]+=max(0,oldhp[i]-S.tanks[i].hp)
        a.advance(acts)
        if tick>=60 and shadow.native_state_bytes()!=a.native_state_bytes():raise ValueError('frame shadow differs')
        if tick>=60:
            obs,_=a.observation(hero);z=obs['self'];opp=next(k for k in obs['players'] if k['id']!=x['id'])
            stationary+=int(math.hypot(z['x']-x0,z['y']-y0)<.5)
            loss=max(0,hp-z['hp']);hit=max(0,target_hp-opp['hp']);damage+=loss;inflicted+=hit
            if loss or hit:log.append(dict(tick=tick,own_hp_delta=z['hp']-hp,opponent_hp_delta=opp['hp']-target_hp,observed_outside_seconds=[x['outsideSeconds'],y['outsideSeconds']]))
    raw,c=a.native_state_bytes()
    if not a.terminal or trace.hexdigest()!=fact['trace_sha256'] or digest(raw+bytes(c))!=fact['terminal_state_sha256']:raise ValueError('trace mismatch')
    return dict(map=fact['map_sha256'],seat=hero,outcome=fact['outcome'],active_steps=postprep,stationary_steps=stationary,outside_observed=outside,one_hp_steps=one,fire_requests=dict(fire),turn=dict(rotate),move=dict(moves),observed_own_hp_drops=damage,observed_opp_hp_drops=inflicted,hp_events=log,frame_verified=True,projectiles_emitted=list(fired),unattributed_projectiles=unattributed,frame_hp_drops=public_drops,storm_damage_counts=list(a.match.S.stormHits[:2]),fatal_credit_slot_plus_one=list(a.match.S.shooter[:2]))
def main():
    p=argparse.ArgumentParser();p.add_argument('--maps',required=True);p.add_argument('--run',required=True);args=p.parse_args();maps=dict(load_maps(args.maps));d=Path(args.run)
    results=[]
    for e in json.loads((d/'report.json').read_text())['matches']:
        files=[q for q in d.glob('*-*.json') if digest(q.read_bytes())==e['tape_sha256']]
        if len(files)!=1:raise ValueError('nonunique/missing tape')
        results.append(replay(maps[e['map_sha256']],json.loads(files[0].read_text())))
    print(json.dumps({'source':'public observations during private referee replay','scope':'HP decrease is not necessarily projectile damage; firing is a request, not necessarily a spawned projectile.','matches':results},indent=2))
if __name__=='__main__':main()
