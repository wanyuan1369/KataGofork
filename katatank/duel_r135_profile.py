"""Actual same-root R133 ordinary-course performance and exact existing cache A/B."""
import cProfile,pstats,io,json,gzip,hashlib,time,math,tempfile,os
from pathlib import Path
import numpy as np,torch
from katatank.duel_r133_course import BASE,arena,read,dump,digest,native_sha,load
from katatank.duel_provenance import identity
from katatank.duel_r118_joint import weight
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.nn_features import encode,root_encode_cache,ACTIONS
from katatank.simultaneous_search import NetworkEvaluator
from katatank.root_prior_search import RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch
from katatank.synchronous_training import GraphTable,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.duel_root_prior import compile_at
from katatank.duel_flight_oracle import compiler
from katatank.root_coverage_profile import EXPERIMENT
from katatank.policy_target_schema import LCB_PROFILE,snapshot
from katatank.behavior_temperature import sample_behavior
DIR=BASE/'r135-root-profile';R=BASE/'r133-course';CP=BASE/'r124-schedule/trained.ckpt';EXPECT='83a948cdff5196753ce1d4cf881144f071b48b39fa58b1ef2e994e0999081f75'
KEYS=[(0,0,'far',60),(1,0,'far',60),(1,0,'near',496),(2,0,'near',484)]
FIRE=np.array([bool(x.get('fire',False)) for x in ACTIONS])
def sha(x):return hashlib.sha256(x).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def nd(x):return dict(shape=x.shape,dtype=str(x.dtype),sha=sha(x.tobytes()))
def restore(ix,seat,tick):
    m=read(R/'maps.json')[ix];d=R/'part1'/f'{ix}-{seat}-route-graph';p=d/'trace.json.gz';rp=read(d/'report.json')
    assert digest(p)==rp['trace_sha'] and digest(R/'registration.json')==rp['registration_sha']
    t=json.load(gzip.open(p,'rt'));a=arena(m);root=None
    for (at,acts),f in zip(t['tape'],t['funnel'],strict=True):
        assert a.tick==at==f['tick']
        if at==tick:root=a.clone()
        a.advance(acts);assert native_sha(a)==f['after_sha']
    assert a.terminal and native_sha(a)==rp['state_sha'] and root is not None
    en=[encode(root,j)[2] for j in (0,1)];o=root.observation(seat)[0];e=next(x for x in o['players'] if x['id']!=o['self']['id']);dist=math.hypot(e['x']-o['self']['x'],e['y']-o['self']['y'])
    return root,dict(map=ix,map_sha=m['map_sha'],seat=seat,tick=tick,trace_sha=digest(p),root_sha=native_sha(root),distance=dist,legal=[x.tolist() for x in en],legal_fire=[int((x&FIRE).sum()) for x in en],source_game_decisions=len(t['tape']),source_terminal_sha=rp['state_sha'])
def register():
    assert digest(CP)==EXPECT
    DIR.mkdir(exist_ok=False);roots=[]
    compiler()
    for ix,seat,kind,tick in KEYS:
        a,s=restore(ix,seat,tick);s['kind']=kind
        assert s['distance']>1000 if kind=='far' else s['distance']<160 and s['legal_fire'][seat]>0
        roots.append(s)
    dump(DIR/'registration.json',dict(source=identity(),weight_sha=digest(CP),r133_reg_sha=digest(R/'registration.json'),r133_maps_sha=digest(R/'maps.json'),roots=roots,visits=16,depth=2,cpuct=1.1,prior_temp=1.1,noise=True,concentration=10.83,mix=.25,seeds=[1350771,1350772],behavior_seed=1350773,behavior_temperature=.15,arms=['no-cache','existing-root-encode-cache'],repetitions=3,scope='four roots retrospectively selected from fixed R133 actual own route-graph tapes only, two far and two actual certified near. No new map, no closed metadata, no Baby execution, no new games. Compare actual original labels, masks, selected successor states. Wall time without profiler separately from cProfile.'))
def one(a,ev,g,libs,lib,on,profiler=None,*,budget=16,depth=2):
    start=time.perf_counter_ns();cacheinfo=None
    if profiler:profiler.enable()
    with root_encode_cache(on) as cache:
      with RootPriorContext(lib,[1350771,1350772],RootPriorConfig(1.1,True,10.83,.25)) as ctx,GraphTable(g) as t,RootPriorSimultaneousSearch(t,*libs,ev,ev.fingerprint.encode(),depth,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx) as s:
        q0=time.perf_counter_ns();v=s.run(a,budget);q1=time.perf_counter_ns();diag=[];tar=snapshot(s,v,diagnostics=diag);rng=np.random.default_rng(1350773);chosen=[];masks=[];features=[]
        for i in (0,1):
            en=encode(a,i);masks.append(en[2].tolist());features.append([nd(x) if isinstance(x,np.ndarray) else x for x in en])
            d=dict(search_visits=v[i],legal=en[2]);d.update((k,x[i]) for k,x in tar.items())
            w=weight(d);u=float(rng.random());_,b=sample_behavior(w,d['legal'],temperature=.15,only_below_prob=1.,known_random_variate=u);chosen.append(int(b.chosen_index))
        end=a.clone();end.advance([dict(ACTIONS[k]) for k in chosen]);q2=time.perf_counter_ns()
        # Entire actual generated search state and target proof, beyond just selected action.
        nodes=[]
        for n in s.nodes.values():
            nodes.append(dict(state=native_sha(n.arena),depth=n.depth,visits=n.visits,stats=n.stats,priors=nd(n.priors),children=[(list(k),native_sha(c.arena)) for k,c in sorted(n.children.items())]))
        evidence=dict(root=native_sha(a),visits=v.tolist(),joint=[[list(x),n] for x,n in sorted(s.root_joint_visits.items())],targets={k:nd(np.asarray(vv)) for k,vv in tar.items()},target_int16=np.asarray(tar['target_int16']).tolist(),root_prior=s.root_prior_trace,features=features,legal=masks,chosen=chosen,successor_sha=native_sha(end),node_proofs=nodes,nodes=len(nodes))
        if on:cacheinfo={k:v for k,v in cache.items() if k!='entries'}
    if profiler:profiler.disable()
    return evidence,dict(total_ms=(time.perf_counter_ns()-start)/1e6,search_ms=(q1-q0)/1e6,labels_action_ms=(q2-q1)/1e6,cache=cacheinfo)
def profile_dump(p):
    s=pstats.Stats(p)
    out=[]
    for (file,line,name),(cc,nc,tt,ct,_) in s.stats.items():
        f=Path(file).name
        if f in ('nn_features.py','duel_safe_fire.py','duel_flight_oracle.py','duel_forward_cert.py','native_arena.py','duel_public_copy.py','simultaneous_search.py','root_prior_search.py','nn_model.py','synchronous_training.py','graph_table.py') or name in ('forward','intern','clone','step_n_frames','conv2d','linear','encode_public','_encode_legacy_public'):
            out.append(dict(file=f,line=line,name=name,calls=nc,exclusive_ms=1000*tt,inclusive_ms=1000*ct))
    return sorted(out,key=lambda x:-x['inclusive_ms'])
def run():
    r=read(DIR/'registration.json');assert identity()==r['source'] and digest(CP)==r['weight_sha']
    compiler();m=load_checkpoint(CP,expected_file_sha256=EXPECT,expected_no_lr_warmup=True).model.eval();ev=NetworkEvaluator(m)
    facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        for ix,s in enumerate(r['roots']):
            a,u=restore(s['map'],s['seat'],s['tick']);assert all(s[k]==v for k,v in u.items())
            base=None;results=[]
            # Alternating order prevents monotone warming from favoring an arm, initial compile and NN preheated outside timing.
            ev(a);one(a,ev,g,libs,lib,False)
            for rep in range(3):
                for on in ([False,True] if rep%2==0 else [True,False]):
                    e,t=one(a,ev,g,libs,lib,on)
                    if base is None:base=e
                    assert canonical(e)==canonical(base),'actual search labels/action/state mismatch'
                    results.append(dict(mode='cache' if on else 'baseline',rep=rep,**t))
            profiles={}
            for on in (False,True):
                pr=cProfile.Profile();e,t=one(a,ev,g,libs,lib,on,pr);assert canonical(e)==canonical(base)
                mode='cache' if on else 'baseline';profiles[mode]=profile_dump(pr);pr.dump_stats(str(DIR/f'root{ix}-{mode}.pstats'))
            dump(DIR/f'root{ix}-evidence.json',dict(root=s,proof=base,proof_sha=sha(canonical(base)),runs=results,profiles=profiles))
            facts.append(dict(index=ix,root=s,proof_sha=sha(canonical(base)),evidence_sha=digest(DIR/f'root{ix}-evidence.json'),baseline_ms=[x['total_ms'] for x in results if x['mode']=='baseline'],cache_ms=[x['total_ms'] for x in results if x['mode']=='cache'],cache_counters=[x['cache'] for x in results if x['mode']=='cache'],nodes=base['nodes'],profiles=profiles))
            print('R135',ix,facts[-1]['baseline_ms'],facts[-1]['cache_ms'],facts[-1]['cache_counters'],flush=True)
    b=[t for u in facts for t in u['baseline_ms']];c=[t for u in facts for t in u['cache_ms']];counts=[u['root']['source_game_decisions'] for u in facts]
    dump(DIR/'report.json',dict(source=identity(),registration_sha=digest(DIR/'registration.json'),facts=facts,mean_baseline_ms=float(np.mean(b)),mean_cache_ms=float(np.mean(c)),median_baseline_ms=float(np.median(b)),median_cache_ms=float(np.median(c)),actual_source_roots_range=[min(counts),max(counts)],hypothetical_per_game_seconds=[min(c)*min(counts)/1000,max(c)*max(counts)/1000],scope='Wall times from 4 roots and 3 matched repeats; cache exact same public primitive key only within offline root. Rough source-root multiplication not speed forecast, no competition deadlines, no new game/training.'))
if __name__=='__main__':
 import sys
 torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 {'register':register,'run':run}[sys.argv[1]]()
