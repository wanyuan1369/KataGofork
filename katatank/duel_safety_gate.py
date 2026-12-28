"""Hard self-damage gate. Reports zero-shot abstention, cannot certify strength."""
import argparse,collections,hashlib,json,tempfile
from pathlib import Path
from katatank.duel_2p_train import new_arena,load_maps
from katatank.duel_event_oracle import Oracle
from katatank.duel_2p_diagnose import replay
from katatank.duel_provenance import setup_id
from katatank.duel_safe_fire import PROFILE,contact,allowed
from katatank.duel_forward_cert import certifier
from katatank.nn_features import ACTIONS
def main():
    p=argparse.ArgumentParser()
    for name in ('log','maps','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--require-guard',action='store_true');args=p.parse_args()
    mp=dict(load_maps(args.maps));log=Path(args.log);facts=[]
    with tempfile.TemporaryDirectory() as temp:
        oracle=Oracle(temp)
        for line in log.read_text().splitlines():
            f=json.loads(line);seat=f['seat'];g=f['map_sha256'];r=mp[g]
            if f['outcome']=='invalid':facts.append(dict(map=g,seat=seat,valid=False));continue
            mode=f['source']['fire_profile'];guard=mode in (PROFILE,'forward-contact-2p-v2','locked-flight-2p-v3')
            if args.require_guard and not guard:raise ValueError('guard not enabled')
            if f['setup_sha256']!=setup_id(r):raise ValueError('setup mismatch')
            fn=Path(str(log)+'.tapes')/(g+'-'+str(seat)+'.json');raw=fn.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=f['tape_file_sha256']:raise ValueError('tape')
            tape=json.loads(raw);c=replay(r,dict(match=f,tape=tape));a=new_arena(r);events=[];eligible=0
            for tick,acts in tape:
                if tick!=a.tick:raise ValueError('tick')
                o,cfg=a.observation(seat);cert=contact(o,cfg)
                if mode in ('forward-contact-2p-v2','locked-flight-2p-v3'):
                    gate=certifier(o,cfg);extra=False
                    if mode=='locked-flight-2p-v3' and o['phase']=='battle':
                        from katatank.duel_flight_oracle import full_flight
                        if any(b['ownerId']==o['self']['id'] for b in o['bullets']):
                            if acts[seat].get('fire') or acts[seat].get('move',0)!=0:raise ValueError('locked shot plan abandoned')
                        else:extra=full_flight(o,cfg)[0]
                    eligible+=int(any(gate(z) for z in ACTIONS[7:] if z['fire']) or extra)
                    if acts[seat].get('fire') and not gate(acts[seat]) and not(extra and acts[seat].get('move',0)==0 and acts[seat].get('turn',0)==0):raise ValueError('uncertified wide shot')
                else:eligible+=int(cert)
                if mode==PROFILE and not allowed(acts[seat],cert):raise ValueError('policy used disabled action')
                events.extend(oracle.step(a,acts))
            selfhits=[e for e in events if e['owner']==seat and e['victim']==seat]
            hits=[e for e in events if e['owner']==seat and e['victim']!=seat]
            fatal_self=not a.match.S.tanks[seat].alive and a.match.S.shooter[seat]==seat+1
            facts.append(dict(map=g,seat=seat,valid=True,outcome=f['outcome'],contact_certificate_frames=eligible,fire_requests=c['fire_requests'].get('True',0),own_shots=c['projectiles_emitted'][seat],unknown_projectiles=c['unattributed_projectiles'],self_hit_events=selfhits,hit_opponent_events=hits,fatal_selfshot=bool(fatal_self)))
    valid=[x for x in facts if x['valid']];total=lambda k:sum(x[k] for x in valid)
    rejected=len(valid)!=len(facts) or not valid or any(x['self_hit_events'] or x['fatal_selfshot'] or x['unknown_projectiles'] for x in valid)
    report=dict(source_eval_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),scope='finite offline development only. Hard safety alone does not establish useful offense.',safety_gate='failed' if rejected else 'sample_pass',games=len(facts),valid=len(valid),WDL=dict(collections.Counter(x['outcome'] for x in valid)),own_shots=total('own_shots'),self_hits=sum(len(x['self_hit_events']) for x in valid),hits_on_opponent=sum(len(x['hit_opponent_events']) for x in valid),selfshot_deaths=total('fatal_selfshot'),eligible_decisions=total('contact_certificate_frames'),details=facts)
    with open(args.out,'x') as fh:json.dump(report,fh,indent=2);fh.write('\n')
    if rejected:raise SystemExit(1)
if __name__=='__main__':main()
