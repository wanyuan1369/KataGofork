"""Independent all archived R73 prefix replay, exact conditional edge offers and
hero-only original target/NN/RNG validation; no new gameplay branch."""
import argparse,collections,gzip,json,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_r73_response_compare import read,put,sha,H,jd,FIRE,BASE,FP,ARMS,HORIZON,BUDGET,DEPTH
from katatank.duel_r73_conditioned_search import ConditionedRivalSearch,nearest,pubsha
from katatank.duel_integrated_selfplay import NetworkEvaluator,RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch,GraphTable,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute,compile_at,weight,sample_behavior,snapshot,EXPERIMENT,LCB_PROFILE
from katatank.policy_target_schema import INTEGRATED_SCHEMA,validate_targets
from katatank.duel_frontload_course import initial,native,rival
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.nn_features import ACTIONS,encode
from katatank.checkpoint import load_checkpoint
from katatank.duel_provenance import identity
from katatank.native_arena import action
def verify_edges(a,seat,tree):
    nodes={(native(a),0):a.clone()};offers={};outside=0
    for v in tree['conditional_offers']:
        k=(v['node_sha'],v['depth']);assert k not in offers;offers[k]=v
    def check_offer(ar,depth):
        k=(native(ar),depth);v=offers[k];cmd=action(rival(*ar.observation(1-seat)));err,j=nearest(cmd)
        assert v['tick']==ar.tick and v['op_public_sha']==pubsha(ar,1-seat) and v['actual_continuous_offer']==cmd and v['nearest_discrete_action']==j and v['quantization_L1']==err and v['nearest_v3_legal']==bool(encode(ar,1-seat)[2][j])
        return cmd
    for edge in tree['conditional_edges']:
        k=(edge['parent_sha'],edge['parent_depth']);ar=nodes[k];cmd=check_offer(ar,edge['parent_depth']);j=edge['hero_action']
        assert cmd==edge['opponent_command'] and encode(ar,seat)[2][j]
        joint=[None,None];joint[seat]=dict(ACTIONS[j]);joint[1-seat]=cmd
        child=ar.clone();child.advance(joint);assert native(child)==edge['child_sha'] and edge['child_depth']==edge['parent_depth']+1
        k2=(edge['child_sha'],edge['child_depth'])
        if k2 in nodes:assert nodes[k2].native_state_bytes()==child.native_state_bytes()
        nodes[k2]=child
    for k,v in offers.items():
        check_offer(nodes[k],v['depth'])
        outside+=int(not v['nearest_v3_legal'])
    return len(offers),len(tree['conditional_edges']),outside
def run(w,out,count):
    torch.set_num_threads(1);reg=read(out/'registration.json');rep=read(out/f'prefix-{count}-report.json')
    assert sha(out/'registration.json')==rep['registration_sha']
    same=read(w/'r73-response/registration.json');assert same['maps']==reg['maps'] and same['budget']==reg['budget'] and same['depth']==reg['depth']
    cp=w/'r71-isolated-lineage/711228-init.ckpt';assert sha(cp)==BASE;e=NetworkEvaluator(load_checkpoint(cp,expected_config='b2c16').model.eval());assert e.fingerprint==FP
    counts=collections.Counter();pairs=[];ends=collections.defaultdict(collections.Counter)
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);oracle=Oracle(d);lib=compile_at(d/'prior');g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        for r in reg['maps'][:count]:
            for seat in (0,1):
                folder=out/f"{r['index']}-{seat}";report=read(folder/'report.json');assert report['baseline_sha']==sha(folder/'baseline.json') and report['roots_sha']==sha(folder/'roots.json')
                base=read(folder/'baseline.json');a=initial(r);tape=base['tape']
                for tick,acts in tape:assert a.tick==tick and acts[1-seat]==rival(*a.observation(1-seat)) and encode(a,seat)[2][ACTIONS.index(acts[seat])];a.advance(acts)
                assert a.terminal and native(a)==base['stats']['terminal_sha']
                for f in report['facts']:
                    info=f['root'];tick=info['tick'];root=initial(r);prefix=[x for x in tape if x[0]<tick]
                    assert H(jd(prefix).encode())==info['prefix_sha']
                    for tt,acts in prefix:assert tt==root.tick;root.advance(acts)
                    assert native(root)==info['root_sha'] and H(b''.join(np.asarray(x).tobytes() for s in (0,1) for x in encode(root,s)))==info['feature_sha']
                    counts['roots']+=1;labels=[]
                    for stats in f['arms']:
                        label=stats['arm'];p=folder/f'{tick}-{label}';assert read(p/'report.json')==stats and sha(p/'trace.json.gz')==stats['trace_sha'] and sha(p/'own-labels.npz')==stats['own_labels_sha']
                        z=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()))
                        with np.load(p/'own-labels.npz',allow_pickle=False) as zz:arr={k:zz[k] for k in zz.files}
                        validate_targets(dict(**arr,schema=INTEGRATED_SCHEMA,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile=EXPERIMENT))
                        a=root.clone();rng=np.random.default_rng(info['seeds'][2]);firstd=None;firstw=None;hits=sh=sf=0
                        with RootPriorContext(lib,info['seeds'][:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx:
                            for k,q in enumerate(z['actual']):
                                t=z['tree'][k];assert a.tick==q['tick']==t['tick'] and native(a)==t['root_sha']
                                en=[encode(a,s) for s in (0,1)];assert np.flatnonzero(en[seat][2]&FIRE).tolist()==q['legal_fire_ids']
                                if firstw is None and q['legal_fire_ids']:firstw=a.tick
                                _,raw=e(a.clone());raw/=raw.sum(1,keepdims=True);rt=t['prior_trace'];assert np.array_equal(raw,[x['raw_normalized'] for x in rt['seats']])
                                pp,ex=ctx.apply(a,raw);assert all(all(rt['seats'][s][key]==v for key,v in ex['seats'][s].items()) for s in (0,1))
                                assert np.array_equal(arr['target_priors'][k],pp[seat])
                                marg=np.zeros((2,len(ACTIONS)),np.int32);assert sum(c for _,c in t['joint'])==BUDGET
                                for pair,c in t['joint']:
                                    j=pair[seat];assert en[seat][2][j];marg[seat,j]+=c
                                    if label=='joint':
                                        assert en[1-seat][2][pair[1-seat]];marg[1-seat,pair[1-seat]]+=c
                                    else:assert pair[1-seat]==-1
                                assert np.array_equal(marg[seat],arr['search_visits'][k])
                                if label=='joint':assert np.array_equal(marg[1-seat],t['opponent_marginal'])
                                else:
                                    assert t['opponent_marginal'] is None
                                    n,ed,off=verify_edges(a,seat,t);counts['exact_conditioned_offers']+=n;counts['exact_conditioned_edges']+=ed;counts['conditioned_offers_outside_own_v3']+=off
                                for name,v in zip(('spatial','global_input','legal','cell','prep'),en[seat]):assert np.array_equal(arr[name][k],v)
                                dd={name:arr[name][k] for name in ('search_visits','target_weights','target_priors','target_utilities','legal','target_scales')};ww=weight(dd);u=float(rng.random());_,sample=sample_behavior(ww,dd['legal'],temperature=.15,only_below_prob=1.,known_random_variate=u)
                                assert np.array_equal(ww,t['behavior_weights']) and u==t['behavior_u'] and sample.chosen_index==arr['chosen'][k]==q['chosen'] and np.array_equal(sample.normalized_probabilities,t['behavior_probs'])
                                acts=q['actual_joint'];rawop=rival(*a.observation(1-seat));cmd=action(rawop);err,oi=nearest(cmd)
                                assert acts[1-seat]==rawop and acts[seat]==ACTIONS[q['chosen']] and cmd==q['enemy_continuous'] and oi==q['enemy_nearest'] and err==q['enemy_quantization_error']
                                if q['request']:
                                    shadow=a.clone();cl,n=physics(shadow,acts,seat);assert cl==q['clock'] and n==q['emitted']
                                hp=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat];ev=oracle.step(a,acts);assert ev==q['events'] and native(a)==q['after_state_sha']
                                if q['request']:assert shadow.native_state_bytes()==a.native_state_bytes()
                                sh+=q['emitted'];hits+=sum(v['owner']==seat and v['victim']!=seat for v in ev);sf+=sum(v['owner']==seat and v['victim']==seat for v in ev)
                                if firstd is None and (any(v['victim']==seat for v in ev) or a.match.S.tanks[seat].hp<hp or a.match.S.stormHits[seat]>storm):firstd=q['tick']
                                counts['actual_and_target_rows']+=1
                        assert native(a)==stats['end_sha'] and firstd==stats['first_own_damage'] and firstw==stats['first_window'] and sh==stats['emitted'] and hits==stats['hits'] and sf==stats['self_hits']
                        reason='terminal' if a.terminal else 'first-own-injury' if firstd is not None else 'horizon';assert reason==stats['stop_reason']
                        ends[label][reason]+=1
                        # Independent complete search rerun on every preregistered initial root.
                        with RootPriorContext(lib,info['seeds'][:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx, GraphTable(g) as table:
                            cls=RootPriorSimultaneousSearch if label=='joint' else ConditionedRivalSearch;extra={} if label=='joint' else dict(hero=seat)
                            with cls(table,*libs,e,e.fingerprint.encode(),DEPTH,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx,**extra) as s:
                                v=s.run(root,BUDGET);tar=snapshot(s,v)
                                assert [[list(pair),int(n)] for pair,n in sorted(s.root_joint_visits.items())]==z['tree'][0]['joint']
                                assert np.array_equal(v[seat],arr['search_visits'][0]) and all(np.array_equal(x[seat],arr[key][0]) for key,x in tar.items())
                                if label!='joint':assert list(s.offer_log.values())==z['tree'][0]['conditional_offers'] and s.edge_log==z['tree'][0]['conditional_edges']
                                counts['independent_full_initial_tree_reruns']+=1
                        labels.append((label,arr['chosen'].tolist(),z['actual']))
                    p1,p2=labels
                    pairs.append(dict(map=r['map_sha'],seat=seat,tick=tick,root_sha=info['root_sha'],same_actual_action_sequence=[x['actual_joint'] for x in p1[2]]==[x['actual_joint'] for x in p2[2]],same_first_own_action=p1[1][0]==p2[1][0]))
    put(out/f'prefix-{count}-independent.json',dict(source=identity(),report_sha=sha(out/f'prefix-{count}-report.json'),counts=dict(counts),termination={k:dict(v) for k,v in ends.items()},pairs=pairs,scope='historical baseline future only selects root per prereg; not available to candidate. No alternate future tape. All own actions guard-legal; exact continuous opposing offers validated by original raw action contract, even when nearest discrete V3 false. All actual raw NN/RNG/joint votes, original processed labels and conditional expanded edge states independently replayed; complete tree rerun on common initial roots only. No bounded victory/guarantee.'))
    print('R73_INDEPENDENT',dict(counts),{k:dict(v) for k,v in ends.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,required=True);a=p.parse_args();run(a.workspace,a.out,a.count)
