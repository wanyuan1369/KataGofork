"""Independent replay of actual R79 roots/conditional offers, raw/processed
targets, guide prior, original RNG and actual terminal TD. No new game branch."""
import argparse,collections,gzip,importlib.util,json,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_r90_failed_root_course import *
import katatank.duel_r79_course as m76
from katatank.policy_target_schema import INTEGRATED_SCHEMA,validate_targets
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
def run(w,out,stage,count):
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 reg=read(out/'registration.json');report=read(out/f'prefix-{count}-report.json');assert reg['source']==identity() and report['registration_sha']==sha(out/'registration.json')
 e=checkpoint(w)
 counts=collections.Counter();facts=[]
 with tempfile.TemporaryDirectory() as tmp:
  d=Path(tmp);oracle=Oracle(d);lib=compile_at(d/'prior');tdlib=build_td(d/'td');g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
  for r in reg['maps'][:count]:
   for seat in (0,1):
    seedstreams=seeds(r['index'],seat)
    for mode in MODES:
     mix=MIXES[mode];m76.MIX=mix
     p=out/f"{stage}-{r['index']}-{seat}-{mode}";stat=read(p/'report.json');assert stat['trace_sha']==sha(p/'trace.json.gz') and stat['labels_sha']==sha(p/'actual-search.npz')
     z=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()))
     with np.load(p/'actual-search.npz',allow_pickle=False) as zz:arr={k:zz[k] for k in zz.files}
     assert stat['multi_visited']==int(np.count_nonzero((arr['search_visits']>0).sum(1)>1)) and stat['multi_processed']==int(np.count_nonzero((arr['target_int16']>0).sum(1)>1))
     assert stat['processed_diff_raw']==int(np.count_nonzero(np.any(np.abs(arr['target_normalized']-arr['search_visits']/BUDGET)>1e-10,axis=1)))
     assert stat['alternatives_chosen']==sum(x['hint'] is not None and x['chosen']!=x['hint'] for x in z['actual'])
     assert stat['processed_offhint_rows']==sum(bool(x['hint'] is not None and np.any(np.delete(arr['target_int16'][i],x['hint'])>0)) for i,x in enumerate(z['actual']))
     # Formula-only validator's internal metadata adapter does NOT assert old
     # simultaneous selfplay provenance; this is a conditional one-seat schema.
     validate_targets(dict(**arr,schema=INTEGRATED_SCHEMA,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile=EXPERIMENT))
     a=root_for(w,out,r,seat,oracle)
     root=a.clone();hp_start=[int(a.match.S.tanks[s].hp) for s in (0,1)];assert not a.terminal;rng=np.random.default_rng(seedstreams[2]);emitted=0;hits=[];hurt=[];selfhit=[]
     with RootPriorContext(lib,seedstreams[:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx:
      for i,x in enumerate(z['actual']):
       tr=z['search'][i];assert a.tick==x['tick']==tr['tick'] and native(a)==tr['root_sha'];en=encode(a,seat)
       for name,val in zip(('spatial','global_input','legal','cell','prep'),en):assert np.array_equal(arr[name][i],val)
       assert np.flatnonzero(en[2]&FIRE).tolist()==x['legal_fire_ids']
       _,raw=e(a.clone());raw/=raw.sum(1,keepdims=True);rt=tr['prior'];assert np.array_equal(raw,[q['raw_normalized'] for q in rt['seats']])
       pp,ex=ctx.apply(a,raw);assert all(all(rt['seats'][s][key]==v for key,v in ex['seats'][s].items()) for s in (0,1))
       expected=pp[seat].copy()
       if mode!='control':
        h=z['guides'][i];assert h['root_sha']==native(a) and h['hint']==x['hint']==h['selected'][0]['chosen'] and en[2][h['hint']]
        # Independently replay the complete chosen beam hint path, not all discarded tree edges.
        cl=a.clone()
        for b in h['selected']:
         assert native(cl)==b['parent_sha'] and encode(cl,seat)[2][b['chosen']] and rival(*cl.observation(1-seat))==b['actual_joint'][1-seat]
         assert oracle.step(cl,b['actual_joint'])==b['events'] and native(cl)==b['after_state_sha']
         counts['guide_path_steps']+=1
        assert rt['guide']['action']==h['hint'] and rt['guide']['mix']==mix and np.array_equal(rt['guide']['pre'],expected)
        expected*=1-mix;expected[h['hint']]+=mix;expected/=expected.sum()
        assert np.array_equal(expected,rt['guide']['applied'])
       else:assert x['hint'] is None and 'guide' not in rt
       assert np.array_equal([arr['root_wl'][i],arr['root_nr'][i]],tr['root_values'][seat]);assert np.array_equal(expected,arr['target_priors'][i]);marg=np.zeros(len(ACTIONS),np.int32)
       for pair,c in tr['joint']:assert pair[1-seat]==-1 and en[2][pair[seat]];marg[pair[seat]]+=c
       assert marg.sum()==BUDGET and np.array_equal(marg,arr['search_visits'][i])
       n,ed,off=verify_edges(a,seat,tr);counts['conditional_offers']+=n;counts['conditional_edges']+=ed;counts['conditioned_opponent_outside_v3']+=off
       dd={k:arr[k][i] for k in ('search_visits','target_weights','target_priors','target_utilities','legal','target_scales')};wgt=weight(dd);u=float(rng.random());_,sample=sample_behavior(wgt,dd['legal'],temperature=schedule_temp(mode,a.tick),only_below_prob=1.,known_random_variate=u)
       assert tr['behavior_temperature']==x['behavior_temperature']==schedule_temp(mode,a.tick) and x['nonhint_probability']==(1-sample.normalized_probabilities[x['hint']] if x['hint'] is not None else None);assert np.array_equal(wgt,tr['behavior_weights']) and u==tr['behavior_u'] and sample.chosen_index==arr['chosen'][i]==x['chosen'] and np.array_equal(sample.normalized_probabilities,tr['behavior_prob'])
       ac=x['actual_joint'];assert ac[1-seat]==rival(*a.observation(1-seat)) and ac[seat]==ACTIONS[x['chosen']]
       if x['request']:cl=a.clone();clock,num=physics(cl,ac,seat);assert clock==x['clock'] and num==x['emitted']
       before=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat];ev=oracle.step(a,ac);assert ev==x['events'] and native(a)==x['after_state_sha']
       if x['request']:assert cl.native_state_bytes()==a.native_state_bytes()
       hi=[v['tick'] for v in ev if v['victim']==seat]
       if not hi and (a.match.S.tanks[seat].hp<before or a.match.S.stormHits[seat]>storm):hi=[x['tick']]
       assert bool(hi)==x['injured'];hurt.extend(hi);hits.extend(v['tick'] for v in ev if v['owner']==seat and v['victim']!=seat);selfhit.extend(v['tick'] for v in ev if v['owner']==v['victim']==seat);emitted+=x['emitted'];counts['rows']+=1
     assert native(a)==stat['end_sha'] and a.terminal==stat['terminal'] and emitted==stat['emitted'] and hits==stat['hits'] and hurt==stat['injuries'] and selfhit==stat['self_hits']
     if a.terminal:
      pts,_=a.scores();points=[pts[i] for i in (0,1)];assert points==stat['points'] and np.array_equal(points,arr['terminal_points'])
      assert not np.any(np.abs(arr['root_nr'])>1e-7)
      w1=(np.clip(arr['root_wl'],-1,1)+1)/2;vals=np.column_stack((w1,1-w1,np.zeros_like(w1)));ps=points[seat]/100;vals=np.vstack((vals,[ps,1-ps,0.]))
      expect=np.stack([[mixture(tdlib,vals,i,f) for f in factors(361)] for i in range(len(w1))]);assert np.array_equal(expect,arr['td']);counts['td_rows']+=len(w1)
     else:assert 'td' not in arr and 'terminal_points' not in arr and stat['td_rows']==0;counts['censored']+=1
     # Complete independent initial search rerun (not every root).
     hint=z['actual'][0]['hint'];cls=Guided if mode!='control' else ConditionedRivalSearch;extra=dict(guide_action=hint) if mode!='control' else {}
     with RootPriorContext(lib,seedstreams[:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx,GraphTable(g) as table:
      with cls(table,*libs,e,e.fingerprint.encode(),DEPTH,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx,hero=seat,**extra) as s:
       vv=s.run(root,BUDGET);tar=snapshot(s,vv);assert np.array_equal(vv[seat],arr['search_visits'][0]) and all(np.array_equal(v[seat],arr[k][0]) for k,v in tar.items())
       assert [[list(pair),int(n)] for pair,n in sorted(s.root_joint_visits.items())]==z['search'][0]['joint'];counts['rerun_initial_searches']+=1
     evs=[x for t in z['actual'] for x in t['events']];own=[x for x in evs if x['owner']==seat and x['victim']!=seat and x['hp_before_damage']>0];enemy_self=[x for x in evs if x['owner']==x['victim']==1-seat];storm=[int(a.match.S.stormHits[s]) for s in (0,1)];hp_end=[int(a.match.S.tanks[s].hp) for s in (0,1)];pure=bool(a.terminal and stat['points'][seat]==100 and len(own)>=hp_start[1-seat] and hp_end[1-seat]<=0 and not enemy_self and not storm[1-seat]);facts.append(dict(map=r['map_sha'],seat=seat,mode=mode,points=stat['points'],terminal=stat['terminal'],td_rows=stat['td_rows'],effective_own_hits=len(own),pure_active_win=pure,root_sha=native(root),root_tick=root.tick,enemy_self_hits=len(enemy_self),storm_hits=storm,hp_end=hp_end,trace_sha=stat['trace_sha'],labels_sha=stat['labels_sha']))
 put(out/f'prefix-{count}-independent.json',dict(source=identity(),report_sha=sha(out/f'prefix-{count}-report.json'),counts=dict(counts),facts=facts,scope='Every actual state/features/RNG/noised+deltamix prior/real votes/processed formula/conditional edge/event/terminal and TD; chosen guide paths replayed, not all discarded beam edges; initial complete MCTS re-run, not all roots. One-seat conditional own-rival offline teacher, never old simultaneous selfplay provenance.'))
 print('R90_VERIFY',stage,dict(counts),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=('full',),default='full');p.add_argument('--count',type=int,choices=(8,),required=True);a=p.parse_args();run(a.workspace,a.out,a.stage,a.count)
