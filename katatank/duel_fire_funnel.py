"""Full public decision and private referee execution audit. Never import into policy."""
import argparse,collections,ctypes as C,hashlib,json,math
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import setup_id
from katatank.duel_safe_fire import contact,point_segment,PROFILE
from katatank.native_arena import action
from katatank.contract import legal_actions
from katatank.nn_features import encode_public,ACTIONS
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.referee_build import load
def unrestricted(o,c):
    f=list(encode_public(o,c));mask=np.zeros_like(f[2])
    for act in legal_actions(o):mask[ACTIONS.index(act)]=True
    f[2]=mask;return tuple(f)
def reason(o,c):
    """Ordered attribution: first failed contact-v1 precondition. Not causality."""
    if o['phase']!='battle':return 'preparation'
    if contact(o,c):return 'certified'
    me=o['self'];e=next(q for q in o['players'] if q['id']!=me['id'])
    if any(b['ownerId']==me['id'] for b in o['bullets']):return 'own_bullet_still_active'
    if o['tick']+4>60*min(o['zone']['startSeconds'],c['stormStart']):return 'zone_window_excluded'
    D=math.hypot(e['x']-me['x'],e['y']-me['y']);u=e['moveSpeed']*4/60;R=6.5 if me['tankType']=='heavy' else 5.
    if D<=32+u+.05:return 'possible_tank_push'
    if abs(D-38)+u>=16+R-.05:return 'outside_contact_distance_even_if_aimed'
    mx=me['x']+38*math.cos(me['angle']);my=me['y']+38*math.sin(me['angle'])
    if math.hypot(mx-e['x'],my-e['y'])+u>=16+R-.05:return 'bearing_outside_contact_cone'
    return 'walls_outline_or_unknown_rule'
def physics(a,acts,seat):
    shadow=a.clone();s=shadow.match.S;clock=[];emitted=0
    if a.tick<60:a.advance(acts);return clock,emitted
    for i,raw in enumerate(acts):
        cmd=action(raw);t=s.tanks[i];t.mv,t.tn,t.fire=cmd['move'],cmd['turn'],int(cmd['fire'])
    for _ in range(4):
        if shadow.terminal:break
        lo=s.nextBulletId;t=s.tanks[seat];cd=int(t.cooldown);free=int(t.maxBullets)-int(t.inFlight);pool_free=any(not b.active for b in s.bullets)
        load()._LIB.step_n_frames(C.byref(s),1);ids={b.id:b.owner for b in s.bullets if lo<=b.id<s.nextBulletId and (b.active or b.age>0 or b.r>0)}
        if len(ids)!=s.nextBulletId-lo:raise ValueError('unmapped projectile')
        new=sum(owner==seat for owner in ids.values());emitted+=new
        clock.append(dict(cooldown=cd,free_slots=free,pool_free=pool_free,emitted=new))
    a.advance(acts)
    if shadow.native_state_bytes()!=a.native_state_bytes():raise ValueError('mismatch')
    return clock,emitted
def main():
    p=argparse.ArgumentParser()
    for k in ('maps','eval','checkpoint','train','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args();torch.set_num_threads(1);model=ModelPrior(load_checkpoint(a.checkpoint).model)
    from katatank.duel_safe_fire import profile
    if profile()!=PROFILE:raise ValueError('this funnel is for contact-v1')
    maps=dict(load_maps(a.maps));d=Path(a.out);d.mkdir(exist_ok=False);hist=collections.Counter();root=collections.Counter();records=[];sumprob=0.;active=0
    fire=np.array([bool(z.get('fire')) for z in ACTIONS]);rows=[]
    def flush(io):
        nonlocal sumprob,active
        if not rows:return
        prob=model([v[0] for v in rows]);masked=model([v[1] for v in rows])
        for (f,g,r),p,q in zip(rows,prob,masked):
            rawfire=bool(fire[np.argmax(p)]);maskedfire=bool(fire[np.argmax(q)])
            r.update(raw_fire_probability=float(p[fire].sum()),raw_argmax_fire=rawfire,masked_fire_probability=float(q[fire].sum()),masked_argmax_fire=maskedfire,search_visits=None)
            if r['reason']!='preparation':
                active+=1;sumprob+=r['raw_fire_probability']
                for key,yes in [('raw_prefers_fire',rawfire),('certified',r['reason']=='certified'),('masked_prefers_fire',maskedfire),('actual_requested',r['requested']),('spawned',r['emitted']>0),('certified_but_not_requested',r['reason']=='certified' and not r['requested']),('certified_ready_but_not_requested',r['reason']=='certified' and not r['requested'] and r['ready_at_least_once']),('would_be_ready_if_requested',r['ready_at_least_once'])]:
                    root[key]+=int(yes)
                hist[r['reason']]+=1
                if maskedfire!=r['requested']:raise ValueError('actor not identical to masked greedy policy')
            io.write(json.dumps(r,separators=(',',':'))+'\n')
        rows.clear()
    with (d/'decisions.jsonl').open('x') as io:
        for line in open(a.eval):
            f=json.loads(line);g=f['map_sha256'];s=f['seat'];r=maps[g]
            if f['outcome']=='invalid':raise ValueError('invalid game')
            if f['model_sha256']!=sha(a.checkpoint) or setup_id(r)!=f['setup_sha256']:raise ValueError('bad binding')
            fn=Path(a.eval+'.tapes')/(g+'-'+str(s)+'.json')
            if sha(fn)!=f['tape_file_sha256']:raise ValueError('tape')
            arena=new_arena(r)
            for tick,acts in json.loads(fn.read_bytes()):
                if tick!=arena.tick:raise ValueError('bad tick')
                o,c=arena.observation(s);rp=reason(o,c);un=unrestricted(o,c);guard=encode_public(o,c)
                sub,emit=physics(arena,acts,s)
                rows.append((un,guard,dict(map=g,seat=s,tick=tick,reason=rp,requested=bool(acts[s].get('fire')),ready_at_least_once=any(v['cooldown']==0 and v['free_slots']>0 and v['pool_free'] for v in sub),private_diagnostics_only=sub,emitted=emit)))
                if len(rows)==24:flush(io)
            raw,cc=arena.native_state_bytes()
            if hashlib.sha256(raw+bytes(cc)).hexdigest()!=f['terminal_state_sha256']:raise ValueError('terminal')
        flush(io)
    train=[]
    for f in sorted(Path(a.train).glob('*.npz')):
        with np.load(f,allow_pickle=False) as z:
            if 'search_visits' not in z:continue
            visit=z['search_visits'];fa=visit[:,fire].sum(1);possible=z['legal'][:,fire].any(1);active_train=~z['prep'].astype(bool)
            train.append(dict(shard=f.name,sha256=sha(f),active_rows=int(active_train.sum()),rows_with_enabled_fire=int((possible&active_train).sum()),roots_visiting_fire=int(((fa>0)&active_train).sum()),fire_visits=int(fa[active_train].sum()),total_visits=int(visit[active_train].sum())))
    report=dict(model_sha256=sha(a.checkpoint),source_eval_sha256=sha(a.eval),active_decisions=active,attribution=dict(hist),metrics=dict(root),mean_raw_fire_probability=sumprob/max(active,1),actual_deployment_search='none: greedy NN; not reported as zero search visits',training_search= train,decisions_sha256=sha(d/'decisions.jsonl'))
    (d/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
