"""Fixed archived-root causal cap fixture, no full-game/learner claim."""
from katatank.duel_r135_profile import *
from katatank.duel_public_copy import fast_public_observation
from katatank.root_coverage_profile import BASELINE
from katatank.playout_cap_experiment import cap,surprise_weights,resolved
from dataclasses import asdict
D=BASE/'r136-cap-fixture'
SEED=1360771
OIDS={'cpp/program/play.cpp':'0cf3f02e5c6cdfec4a1d42574006e51169e41010','cpp/configs/training/selfplay1.cfg':'100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb','cpp/dataio/trainingwrite.cpp':'8a77a7efc101252bf66ae3f16a36f65fc0d71294'}
def register():
    D.mkdir(exist_ok=False)
    old=read(BASE/'r135-eight-profile/report.json')
    rr=[x['root'] for x in old['facts']]
    import subprocess
    for ref in ('7c2d949c89872bcb040e8ee1189cd3193ee4a3bb','16c74994afef323d2de715f671547410fe948504','HEAD'):
        for p,oid in OIDS.items(): assert subprocess.check_output(['git','rev-parse',f'{ref}:{p}'],text=True).strip()==oid
    dump(D/'registration.json',dict(source=identity(),source_blob_oids=OIDS,roots=rr,old_report_sha=digest(BASE/'r135-eight-profile/report.json'),weight_sha=digest(CP),cap_seed=SEED,behavior_seed=1350773,root_seeds=[1350771,1350772],behavior_temperature=.15,depth='far1/near2 both arms',scope='No new game or terminal TD: fixed archived roots, actual search targets/value/behavior/successor retained. Archived terminal hashes not counterfactual outcomes. One joint draw per 4-frame decision. Fresh trees; no Go specific branches; synthetic surprise math only. No training admission. Two exact repeats per arm.'))
def evaluate(a,ev,g,libs,lib,c,depth):
    t0=time.perf_counter_ns()
    with fast_public_observation(True),root_encode_cache(True) as cache,RootPriorContext(lib,[1350771,1350772],RootPriorConfig(c.temperature,c.noise,10.83,.25)) as ctx,GraphTable(g) as tab,RootPriorSimultaneousSearch(tab,*libs,ev,ev.fingerprint.encode(),depth,root_coverage_profile=EXPERIMENT if c.coverage else BASELINE,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx) as s:
        v=s.run(a,c.budget);tar=snapshot(s,v);rng=np.random.default_rng(1350773);selected=[];behavior=[];legal=[]
        for i in (0,1):
            mask=encode(a,i)[2];legal.append(mask.tolist())
            d=dict(search_visits=v[i],legal=mask);d.update((k,x[i]) for k,x in tar.items())
            w=weight(d);u=float(rng.random());prob,b=sample_behavior(w,mask,temperature=.15,only_below_prob=1.,known_random_variate=u)
            selected.append(int(b.chosen_index));behavior.append(dict(weights=w.tolist(),probabilities=list(b.normalized_probabilities),u=u))
        next=a.clone();next.advance([dict(ACTIONS[x]) for x in selected])
        root_values=[[x['winLossValueAvg'],x['noResultValueAvg']] for x in s.root.stats]
        e=dict(cap=asdict(c),root=native_sha(a),joint=[[list(x),n] for x,n in sorted(s.root_joint_visits.items())],raw=v.tolist(),targets={k:x.tolist() for k,x in tar.items()},root_values=root_values,root_prior=s.root_prior_trace,forced_events=s.root_forced_events,behavior=behavior,action=selected,legal=legal,successor=native_sha(next),coverage_coeff=s.sp.rootDesiredPerChildVisitsCoeff)
        assert sum(x[1] for x in e['joint'])==c.budget and (v.sum(1)==c.budget).all()
        assert not np.any(v[~np.array(legal)])
        if c.cheap:
            assert e['coverage_coeff']==0 and not e['forced_events'] and all(x['raw_normalized']==x['applied_policy'] for x in e['root_prior']['seats'])
        return e,(time.perf_counter_ns()-t0)/1e6
def math_fixture():
    # 1 full and 3 cheap; high-surprise zero-initial row gets weight.
    w=[1,0,0,0];p=[.2,.8,.05,.01];v=[.02,.7,.8,.9]
    q=surprise_weights(w,p,v);assert q[1]>0 and q[2]==q[3]==0 and abs(float(q.sum())-1)<1e-6
    assert np.array_equal(surprise_weights([0,0],[1,2],[1,2]),[0,0])
    assert cap(.749999).cheap and not cap(.75).cheap and not cap(.1,force_full=True).cheap
    assert resolved(.5,.49)==1 and resolved(.5,.5)==0 and resolved(1.2,.5)==1
    bad=0
    for fn,args in [(cap,(float('nan'),)),(cap,(1,)),(cap,(-.1,)),(surprise_weights,([1],[1,2],[0])),(surprise_weights,([2],[1],[0])),(surprise_weights,([1],[-1],[0])),(resolved,(1,1))]:
        try:fn(*args)
        except ValueError:bad+=1
        else:raise AssertionError(args)
    # Independent closed form: p weights .2/.5; v weights .02/0.
    expected=np.asarray([.4+.5*.2/.7+.1,.5*.5/.7,0,0],np.float32)
    assert np.array_equal(q,expected)
    return dict(scope='synthetic mathematical supplied surprise inputs, not from these unrelated roots or a complete Tank trajectory',initial=w,policy_surprise=p,value_surprise=v,final_expectation=q.tolist(),independent_closed_form=expected.tolist(),resolved_example=[resolved(x,.1) for x in q],negative_controls=bad)
def run():
    reg=read(D/'registration.json');assert reg['source']==identity() and reg['weight_sha']==digest(CP)
    compiler();ev=NetworkEvaluator(load_checkpoint(CP,expected_file_sha256=EXPECT,expected_no_lr_warmup=True).model.eval());rng=np.random.default_rng(SEED);facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        for i,spec in enumerate(reg['roots']):
            a,u=restore(spec['map'],spec['seat'],spec['tick']);assert all(spec[k]==v for k,v in u.items())
            depth=1 if spec['kind']=='far' else 2; ev(a);draw=float(rng.random());arms={}
            for name,c in [('full',cap(draw,force_full=True)),('mixed',cap(draw))]:
                proof=None;times=[]
                for rep in range(2):
                    e,t=evaluate(a,ev,g,libs,lib,c,depth)
                    if proof is None:proof=e
                    else:assert canonical(e)==canonical(proof)
                    times.append(t)
                arms[name]=dict(proof=proof,times=times)
            if not arms['mixed']['proof']['cap']['cheap']:assert canonical(arms['full']['proof'])==canonical(arms['mixed']['proof'])
            dump(D/f'root{i}.json',dict(spec=spec,arms=arms))
            facts.append(dict(index=i,evidence_sha=digest(D/f'root{i}.json'),depth=depth,draw=draw,arms={n:dict(cap=z['proof']['cap'],joint_branches=len(z['proof']['joint']),action=z['proof']['action'],root_values=z['proof']['root_values'],raw_positive=[sum(x>0 for x in y) for y in z['proof']['raw']],target_positive=[sum(x>0 for x in y) for y in z['proof']['targets']['target_int16']],times=z['times']) for n,z in arms.items()}))
            print(i,facts[-1],flush=True)
    math=math_fixture();dump(D/'math.json',math)
    dump(D/'report.json',dict(source=identity(),registration_sha=digest(D/'registration.json'),facts=facts,math_sha=digest(D/'math.json'),full_actual_visits=sum(x['arms']['full']['cap']['budget'] for x in facts),mixed_actual_visits=sum(x['arms']['mixed']['cap']['budget'] for x in facts),full_ms=sum(sum(x['arms']['full']['times']) for x in facts),mixed_ms=sum(sum(x['arms']['mixed']['times']) for x in facts),scope=reg['scope'],open=['Full terminal integration and genuine policy/value surprise computation; postgame weight sampling/TD preservation; tree retention, FPU root distinction, symmetry, Go reduceVisits and reanalysis not implemented. No strength or full game throughput claim.']))
if __name__=='__main__':
 import sys
 torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 {'register':register,'run':run}[sys.argv[1]]()
