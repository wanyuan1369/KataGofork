"""R68 retained real development tapes only. No new actor executions or games.
Exact full locked-flight V3 mask, not the old contact-v1 proxy.
"""
import argparse,collections,hashlib,json,subprocess,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_provenance import identity,setup_id
from katatank.duel_2p_train import load_maps,new_arena
from katatank.nn_features import ACTIONS,encode_public,FEATURE_SCHEMA
from katatank.trajectory import ModelPrior
from katatank.checkpoint import load_checkpoint
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
FIRE=np.array([bool(a.get('fire')) for a in ACTIONS])
def h(b):return hashlib.sha256(b).hexdigest()
def sha(p):return h(p.read_bytes())
def jd(x):return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False)
def sumrows(rows):
    c=collections.Counter();valid=[r for r in rows if r['valid']]
    for r in valid:
        c.update(r['counts']);c['no_window_games']+=int(r['counts']['eligible']==0);c['window_games']+=int(r['counts']['eligible']>0);c['no_pre_own_window_games']+=int(r['counts']['eligible_before_own']==0);c['no_pre_either_window_games']+=int(r['counts']['eligible_before_either']==0)
    return dict(games=len(rows),valid=len(valid),invalid=len(rows)-len(valid),counts=dict(c),invalid_reasons=dict(collections.Counter(r['invalid']['reason'] for r in rows if not r['valid'])))
def main(w,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out.mkdir(exist_ok=False)
    folder=w/'r68-ordinary-96';regfile=folder/'registration.json';confile=folder/'conclusion.json'
    reg=json.loads(regfile.read_bytes());con=json.loads(confile.read_bytes());assert sha(regfile)==con['registration_sha'] and con['total']==96
    oldreg=w/'r64-original-spawn-pair/registration.json';assert sha(oldreg)==reg['development_roster_sha'];orig=json.loads(oldreg.read_bytes())
    mp=w/'private-fixtures/extra-dev-maps.json';assert sha(mp)==orig['map_sha'];maps=dict(load_maps(mp))
    code=identity();assert code['fire_profile']=='locked-flight-2p-v3' and FEATURE_SCHEMA=='katatank-public-subcell-v2' and not code['dirty']
    # Original actor/mask files must match actual historical source exactly.
    paths=['nn_features.py','duel_safe_fire.py','duel_forward_cert.py','duel_flight_oracle.py','duel_subcell_features.py','native_arena.py','nn_model.py','trajectory.py','duel_2p_train.py','referee_build.py','checkpoint.py','duel_event_oracle.py','duel_fire_funnel.py']
    blobs={}
    for name in paths:
        path='katatank/'+name
        actual=subprocess.check_output(['git','show',reg['source']['commit']+':'+path])
        local=Path(path).read_bytes();assert actual==local,(path,'source drift')
        blobs[path]=h(local)
    allrows=[];windowrows=[];maskcache={};cached=0;computed=0
    with tempfile.TemporaryDirectory() as td:
        oracle=Oracle(td)
        for model,info in reg['models'].items():
            cp=w/'r68-mix'/model/'candidate.ckpt';assert sha(cp)==info['sha']==con['models'][model]['canonical_sha']
            prior=ModelPrior(load_checkpoint(cp,expected_config='b2c16').model.eval());assert prior.fingerprint==info['raw']
            log=folder/(model+'.jsonl');verdict=folder/(model+'-verdict.json')
            assert sha(log)==con['models'][model]['source_log_sha'] and sha(verdict)==con['models'][model]['verdict_sha']
            old=json.loads(verdict.read_bytes());assert old['source_eval_sha256']==sha(log)
            rr=[json.loads(l) for l in log.read_text().splitlines()]
            assert [[r['map_sha256'],r['seat'],r['seed'],r['setup_sha256']] for r in rr]==reg['roster']
            modelrows=[]
            for r in rr:
                seat=r['seat'];geo=r['map_sha256'];setting=maps[geo]
                assert setup_id(setting)==r['setup_sha256'] and r['model_sha256']==info['sha'] and r['source']==reg['source'] and r['opponent']==reg['opponent'] and not r['profile_ablation'] and r['training_profile']=='locked-flight-2p-v3'
                tp=Path(str(log)+'.tapes')/(geo+'-'+str(seat)+'.json')
                rec=dict(model=model,map=geo,seat=seat,model_sha=sha(cp),source_log_sha=sha(log),outcome=r['outcome'],valid=r['outcome']!='invalid')
                if not rec['valid']:
                    assert not tp.exists() and 'tape_file_sha256' not in r
                    rec.update(invalid=r['invalid'],counts=None,unavailable='no partial/complete tape retained; no estimated opportunity count')
                    modelrows.append(rec);continue
                raw=tp.read_bytes();assert h(raw)==r['tape_file_sha256']
                a=new_arena(setting);trace=hashlib.sha256();events=[];count=collections.Counter();first_own=None;first_either=None
                for tick,acts in json.loads(raw):
                    assert a.tick==tick
                    o,c=a.observation(seat);key=h(jd([o,c]).encode())
                    if key in maskcache:l,enc=maskcache[key];cached+=1
                    else:
                        enc=encode_public(o,c);l=enc[2];enc=enc if (l&FIRE).any() else None;maskcache[key]=(l.copy(),enc);computed+=1
                    idx=ACTIONS.index(acts[seat]);assert l[idx],(model,geo,seat,tick,'illegal recorded action')
                    elig=np.flatnonzero(l&FIRE);req=bool(FIRE[idx]);count['decisions']+=1
                    if tick>=60:count['battle_decisions']+=1
                    preown=first_own is None;preeither=first_either is None
                    if tick>=60:
                        count['battle_before_own' if preown else 'battle_after_own']+=1
                        count['battle_before_either' if preeither else 'battle_after_either']+=1
                    wr=None
                    if len(elig):
                        count['eligible']+=1;count['eligible_before_own' if preown else 'eligible_after_own']+=1;count['eligible_before_either' if preeither else 'eligible_after_either']+=1
                        p=prior([enc])[0];assert int(np.argmax(p))==idx,(model,geo,seat,tick,'window NN action mismatch')
                        hold=np.flatnonzero(l&~FIRE);assert len(hold)
                        if not req:count['declined']+=1;count['declined_before_own' if preown else 'declined_after_own']+=1
                        best_fire=float(p[elig].max());best_hold=float(p[hold].max())
                        wr=dict(model=model,map=geo,seat=seat,tick=tick,public_sha=key,legal_fire_ids=elig.tolist(),recorded_action=idx,requested=req,before_own_damage=preown,before_either_damage=preeither,fire_mass=float(p[elig].sum()),best_fire=best_fire,best_hold=best_hold,hold_minus_fire=best_hold-best_fire,picked_prob=float(p[idx]),same_motion_fire_legal=bool(l[ACTIONS.index({**ACTIONS[idx],'fire':True})]) if tick>=60 else False)
                    else:assert not req
                    # Own projectile creation under requested fire is counted by unchanged C
                    # observer; a non-firing command cannot spawn in this referee.
                    clock=[];emitted=0
                    if req:
                        count['requests']+=1;shadow=a.clone();clock,emitted=physics(shadow,acts,seat)
                        count['emitted']+=emitted;count['emission_requests']+=int(emitted>0);count['requested_not_emitted']+=int(emitted==0)
                    hp0=[a.match.S.tanks[i].hp for i in (0,1)];storm0=[a.match.S.stormHits[i] for i in (0,1)]
                    ev=oracle.step(a,acts);events.extend(ev)
                    if req:assert shadow.native_state_bytes()==a.native_state_bytes()
                    hp1=[a.match.S.tanks[i].hp for i in (0,1)];storm1=[a.match.S.stormHits[i] for i in (0,1)]
                    hurt=[any(e['victim']==j for e in ev) or hp1[j]<hp0[j] or storm1[j]>storm0[j] for j in (0,1)]
                    if first_own is None and hurt[seat]:first_own=dict(decision_tick=tick,projectile_event_ticks=[e['tick'] for e in ev if e['victim']==seat],storm_delta=storm1[seat]-storm0[seat])
                    if first_either is None and any(hurt):first_either=dict(decision_tick=tick,projectile_event_ticks=[e['tick'] for e in ev],storm_deltas=[b-a for a,b in zip(storm0,storm1)])
                    if wr is not None:
                        wr.update(emitted=emitted,clock=clock,own_hurt_this_transition=bool(hurt[seat]),either_hurt_this_transition=bool(any(hurt)))
                        windowrows.append(wr)
                    trace.update(jd(acts).encode()+b'\n')
                st,ch=a.native_state_bytes();assert a.terminal and a.tick==r['tick'] and h(st+bytes(ch))==r['terminal_state_sha256'] and trace.hexdigest()==r['trace_sha256']
                pts,_=a.scores();assert [pts[i] for i in (0,1)]==r['scores']
                count['hits']=sum(e['owner']==seat and e['victim']!=seat for e in events)
                count['self_hits']=sum(e['owner']==seat and e['victim']==seat for e in events)
                count['enemy_hits']=sum(e['owner']!=seat and e['victim']==seat for e in events)
                count['storm']=a.match.S.stormHits[seat]
                for k in ('eligible','eligible_before_own','eligible_after_own','eligible_before_either','eligible_after_either','requests','declined','declined_before_own','declined_after_own','emission_requests','emitted','requested_not_emitted'):count.setdefault(k,0)
                assert count['eligible']==count['requests']+count['declined']
                # Existing independent verdict shots/hits/self hits must agree.
                v=next(x for x in old['details'] if x['map']==geo and x['seat']==seat)
                assert v['valid'] and count['emitted']==v['own_shots'] and count['hits']==len(v['hit_opponent_events']) and count['self_hits']==len(v['self_hit_events'])
                rec.update(tape_sha=h(raw),terminal_sha=r['terminal_state_sha256'],counts=dict(count),first_own_damage=first_own,first_either_damage=first_either,old_contact_proxy=v['contact_certificate_frames'])
                modelrows.append(rec)
            allrows.extend(modelrows)
            assert len(modelrows)==16 and sum(r['valid'] for r in modelrows)==con['models'][model]['valid']
            (out/(model+'.json')).write_text(json.dumps(dict(summary=sumrows(modelrows),rows=modelrows),indent=2))
            print('MODEL',model,sumrows(modelrows),flush=True)
    assert len(allrows)==96 and sum(r['valid'] for r in allrows)==71
    wp=out/'windows.jsonl';wp.write_text(''.join(jd(x)+'\n' for x in windowrows));rp=out/'matches.jsonl';rp.write_text(''.join(jd(x)+'\n' for x in allrows))
    result=dict(source=code,source_actor_blobs=blobs,registration_sha=sha(regfile),conclusion_sha=sha(confile),rows_sha=sha(rp),windows_sha=sha(wp),unique_public_mask_evaluations=computed,exact_public_mask_cache_hits=cached,scope='same retained development complete tapes. Invalid missing tapes not inferred. First damage classified by whether a prior transition inflicted injury to own/either; exact event ticks retained for projectile. No external opponent execution, training or tuning.',overall=sumrows(allrows),by_model={m:sumrows([r for r in allrows if r['model']==m]) for m in reg['models']},by_map={m:sumrows([r for r in allrows if r['map']==m]) for m in maps},by_seat={str(i):sumrows([r for r in allrows if r['seat']==i]) for i in (0,1)},windows=len(windowrows))
    (out/'report.json').write_text(json.dumps(result,indent=2));print('R68_FUNNEL_OK',result['overall'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
