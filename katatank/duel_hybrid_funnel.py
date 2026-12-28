"""Re-execute own frozen hybrid on legal observations, verify actual tape and native spawn.
No opponent code is loaded. Private diagnostics never enter the actor. Not NN-only.
"""
import argparse,collections,hashlib,json
from pathlib import Path
import torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_2p_pool import sha
from katatank.duel_provenance import setup_id,identity
from katatank.duel_hybrid_binding import binding,PARAMS
from katatank.duel_performance_binding import performance_binding,tape_binding
from katatank.duel_public_guide import Guide,choose_with_cache
from katatank.duel_safe_fire import profile
from katatank.duel_forward_cert import certifier
from katatank.duel_flight_oracle import full_flight
from katatank.duel_fire_funnel import physics
from katatank.nn_features import ACTIONS,encode_public
from katatank.trajectory import ModelPrior
from katatank.checkpoint import load_checkpoint

def classify(o,c,act):
    if o['phase']=='preparation':return 'preparation',False,None
    locked=any(b['ownerId']==o['self']['id'] for b in o['bullets'])
    if locked:
        if act.get('fire') or act.get('move',0)!=0:raise ValueError('locked shot plan abandoned')
        return 'own_bullet_in_flight_locked',False,None
    gate=certifier(o,c)
    candidates=[a for a in ACTIONS[7:] if a['fire'] and gate(a)]
    # Same certified alternatives as the Guide. full_flight is only consulted
    # when no short forward action passes, never as a weakened fallback.
    extra=not candidates and full_flight(o,c)[0]
    eligible=bool(candidates or extra)
    chosen='forward-contact' if act in candidates else 'full-flight' if extra and act==dict(move=0,turn=0,fire=True) else None
    if bool(act.get('fire')) and not chosen:raise ValueError('uncertified action')
    return ('certified' if eligible else 'no_public_certificate'),eligible,chosen

def main():
    p=argparse.ArgumentParser()
    for k in ('maps','eval','checkpoint','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--decision-cache',choices=['off','on']);a=p.parse_args();torch.set_num_threads(1)
    if profile()!=PARAMS['fire_profile']:raise ValueError('wrong hybrid fire profile')
    from katatank.duel_flight_oracle import compiler
    compiler()
    code=identity();model_sha=sha(a.checkpoint);bind=binding(model_sha,code) if a.decision_cache is None else performance_binding(model_sha,code,a.decision_cache)
    model=ModelPrior(load_checkpoint(a.checkpoint).model);maps=dict(load_maps(a.maps));d=Path(a.out);d.mkdir(exist_ok=False)
    hist=collections.Counter();metrics=collections.Counter();invalid=0;seen=0
    with (d/'decisions.jsonl').open('x') as io:
        for line in Path(a.eval).read_text().splitlines():
            f=json.loads(line);g,s=f['map_sha256'],f['seat'];r=maps[g]
            if f['source']!=code or f.get('policy_binding')!=bind or f['setup_sha256']!=setup_id(r) or f['model_sha256']!=model_sha:raise ValueError('policy/source/map binding')
            if a.decision_cache is not None and f.get('decision_cache')!=a.decision_cache:raise ValueError('cache arm mismatch')
            if f['outcome']=='invalid':invalid+=1;continue
            if a.decision_cache is not None and f.get('tape_policy_sha256')!=tape_binding(bind,f['tape_file_sha256'],f['trace_sha256']):raise ValueError('tape cache binding mismatch')
            fn=Path(a.eval+'.tapes')/(g+'-'+str(s)+'.json')
            if sha(fn)!=f['tape_file_sha256']:raise ValueError('tape hash mismatch')
            arena=new_arena(r);guide=Guide('sniper',None,None);trace=hashlib.sha256()
            for tick,acts in json.loads(fn.read_bytes()):
                if tick!=arena.tick:raise ValueError('tick mismatch')
                o,c=arena.observation(s)
                expected=choose_with_cache(o,c,model,guide,a.decision_cache)
                if expected!=acts[s]:raise ValueError('reconstructed guide action differs from tape')
                reason,eligible,cert=classify(o,c,expected)
                sub,emit=physics(arena,acts,s)
                trace.update(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n')
                requested=bool(expected.get('fire'));ready=any(z['cooldown']==0 and z['free_slots']>0 and z['pool_free'] for z in sub)
                row=dict(map=g,seat=s,tick=tick,reason=reason,requested=requested,ready_at_least_once=ready,
                    action=expected,reconstructed_action=expected,policy_sha256=bind['policy_sha256'],certified_window=eligible,selected_certificate=cert,
                    private_diagnostics_only=sub,emitted=emit)
                if a.decision_cache is not None:row['decision_cache']=a.decision_cache
                if reason!='preparation':
                    hist[reason]+=1
                    for k,v in [('certified_window',eligible),('actual_requested',requested),('actual_emitted',emit),('certified_not_requested',eligible and not requested),('would_be_ready_if_requested',ready)]:metrics[k]+=int(v)
                io.write(json.dumps(row,separators=(',',':'))+'\n');seen+=1
            raw,cc=arena.native_state_bytes()
            if hashlib.sha256(raw+bytes(cc)).hexdigest()!=f['terminal_state_sha256'] or trace.hexdigest()!=f['trace_sha256']:raise ValueError('terminal/trace mismatch')
    report=dict(schema='katatank-hybrid-funnel-v1',model_sha256=model_sha,policy_binding=bind,source_eval_sha256=sha(a.eval),active_decisions=sum(hist.values()),
        attribution=dict(hist),metrics=dict(metrics),verified_action_decisions=seen,invalid_games=invalid,
        actual_deployment_search='none; public deterministic guide with frozen NN tie-break, not NN-only',
        decisions_sha256=sha(d/'decisions.jsonl'))
    if a.decision_cache is not None:report['decision_cache']=a.decision_cache
    (d/'report.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
