"""R81 lossless offline teacher root memo benchmark. No new policy or games.
Frozen archived R79 states and RNG replay only. Serialized public key cache
is opt-in, no changed actions or safety authority.
"""
import argparse,collections,cProfile,gzip,hashlib,json,math,pstats,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r79_course import *
from katatank.nn_features import root_encode_cache
ARCHIVE_REG='8534a1ca7abedefe8b88be458b853c33eead3fff59ed54113f443deb33f5ce84'
ARCHIVE_REPORT='9b21ebb35c4da5a48fff4acd20febcc972566c6535f89937f083687f746bf45d'
REPEATS=3
def load_record(p):
    s=read(p/'report.json');assert sha(p/'trace.json.gz')==s['trace_sha'] and sha(p/'actual-search.npz')==s['labels_sha']
    t=json.loads(gzip.decompress((p/'trace.json.gz').read_bytes()))
    with np.load(p/'actual-search.npz',allow_pickle=False) as z:arr={k:z[k] for k in z.files}
    return s,t,arr
def initial_battle(r):
    a=initial(r)
    for _ in range(15):a.advance([{},{}])
    assert native(a)==r['initial_sha'];return a
def rootinfo(r,seat,mode,i,a,rec,stats):
    ob,co=a.observation(seat);own=sum(b['ownerId']==ob['self']['id'] for b in ob['bullets'])
    return dict(map=r['map_sha'],index=r['index'],stratum=r['stratum'],seat=seat,mode=mode,row=i,tick=a.tick,own_active=own,enemy_active=len(ob['bullets'])-own,root_sha=native(a),public_sha=H(jd([ob,co]).encode()),trace_sha=stats['trace_sha'],labels_sha=stats['labels_sha'])
def register(w,out):
    out.mkdir(exist_ok=False);d=w/'r79-course';assert sha(d/'registration.json')==ARCHIVE_REG and sha(d/'prefix-12-report.json')==ARCHIVE_REPORT
    reg=read(d/'registration.json');allroots=[];controls=[]
    for r in reg['maps']:
        for seat in (0,1):
            # Unconditionally use all 24 guide initial roots. Add first actual
            # own-projectile root for every guide map-seat where present.
            # If none across guide, add first actual own-projectile root per control.
            for mode in ('guide','control'):
                p=d/f"full-{r['index']}-{seat}-{mode}";st,rec,_=load_record(p);a=initial_battle(r);first=None
                for i,x in enumerate(rec['actual']):
                    assert a.tick==x['tick'] and native(a)==rec['search'][i]['root_sha']
                    info=rootinfo(r,seat,mode,i,a,rec,st)
                    if i==0 and mode=='guide':allroots.append(info)
                    if info['own_active'] and first is None:first=info
                    a.advance(x['actual_joint']);assert native(a)==x['after_state_sha']
                assert a.terminal and native(a)==st['end_sha']
                if first is not None:
                    (allroots if mode=='guide' else controls).append(first)
    if not any(r['own_active'] for r in allroots):allroots+=controls
    assert len(allroots)>=24 and allroots[0]['tick']==60
    plan=dict(source=identity(),archive_reg=ARCHIVE_REG,archive_report=ARCHIVE_REPORT,checkpoint_sha=BASE,model_fingerprint=FP,selection='All 24 archived R79 guide initial guide roots by 12 maps x two seats, plus first actually visible own-shell root per guide map-seat if present; if none across guide, first own-shell roots per control. No new trajectory, no easy/win selection.',roots=allroots,repeat=REPEATS,order='alternate baseline/cache per root/repeat parity; warm one unused root both arms outside measurements; include beam+MCTS+root features+actual four-frame referee transition. Prior/RNG prefix restoration not charged to either arm; measured separately. cProfile same first selected root separate from speed.',equivalence='Historical root prior ELF SHA is explicitly separately preserved; both current arms identical full trace including current ELF SHA; archived match requires every other semantic field exact. No timing keys in exact trace comparisons; all encoded arrays, raw joint visits, processed PVT, root/Q, prior/noise/RNG, chosen beam path & all candidate edges, conditional offers/edges in original order, actual event/emission and successor state exact vs archived. No terminal target regeneration from a partial root; archived full match terminal+TD unchanged. Exact public marshal key, terminal/profile, fresh array copy, context scope.')
    put(out/'registration.json',plan);print('R81_REGISTER',len(allroots),'own_active',sum(r['own_active']>0 for r in allroots),flush=True)
def clean_timing(x):
    if isinstance(x,dict):return {k:clean_timing(v) for k,v in x.items() if k not in ('seconds','search_ms','median_ms','step_ms','guide_ms','total_ms','over100')}
    if isinstance(x,list):return [clean_timing(v) for v in x]
    return x
def restore(r,info,rec,lib):
    seat=info['seat'];a=initial_battle(r);seeds=[791000+r['index']*1000+seat*100+k for k in range(3)];ctx=RootPriorContext(lib,seeds[:2],RootPriorConfig(1.1,True,10.83,.25));rng=np.random.default_rng(seeds[2])
    for i,x in enumerate(rec['actual'][:info['row']]):
        tr=rec['search'][i];raw=np.array([q['raw_normalized'] for q in tr['prior']['seats']]);_,ex=ctx.apply(a,raw)
        assert ex['seats']==tr['prior']['seats'] and float(rng.random())==tr['behavior_u']
        a.advance(x['actual_joint']);assert native(a)==x['after_state_sha']
    assert native(a)==info['root_sha'];u=float(rng.random());assert u==rec['search'][info['row']]['behavior_u']
    return a,ctx,u
def single(root,seat,mode,e,g,libs,ctx,u,orc,on,*,reuse_rank=False):
    a=root.clone();hint=None;guide=None;start=time.perf_counter_ns()
    with root_encode_cache(on) as cache:
        enc=encode(a,seat);fireids=np.flatnonzero(enc[2]&FIRE).tolist();gstart=time.perf_counter_ns()
        if mode=='guide':
            gs,gtr,gt,_=beamroll(a,seat,orc,reuse_rank=reuse_rank);hint=gtr[0]['chosen'];assert enc[2][hint]
            guide=dict(tick=a.tick,root_sha=native(a),hint=hint,report=gs,selected=gtr,tree=gt)
        gms=(time.perf_counter_ns()-gstart)/1e6
        with GraphTable(g) as table:
            cls=Guided if mode=='guide' else ConditionedRivalSearch;kw=dict(guide_action=hint) if mode=='guide' else {}
            with cls(table,*libs,e,e.fingerprint.encode(),DEPTH,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1,root_prior=ctx,hero=seat,**kw) as s:
                v=s.run(a,BUDGET);diag=[];tar=snapshot(s,v,diagnostics=diag);q=np.zeros(len(ACTIONS),np.float32)
                for k,arm in s.root.arms[seat].items():q[k]=arm.snapshot(seat,int(v[seat,k]))['winLossValueAvg']
                d=dict(tick=a.tick,seat=seat,search_visits=v[seat],search_q_wl=q,root_wl=s.root.stats[seat]['winLossValueAvg'],root_nr=s.root.stats[seat]['noResultValueAvg'])
                d.update(zip(('spatial','global_input','legal','cell','prep'),enc));d.update((k,x[seat]) for k,x in tar.items())
                w=weight(d);temp=schedule_temp(mode,a.tick);_,sample=sample_behavior(w,d['legal'],temperature=temp,only_below_prob=1.,known_random_variate=u);j=int(sample.chosen_index);d['chosen']=j
                tr=dict(tick=a.tick,root_sha=native(a),prior=s.root_prior_trace,joint=[[list(p),int(n)] for p,n in sorted(s.root_joint_visits.items())],root_values=[[r['winLossValueAvg'],r['noResultValueAvg']] for r in s.root.stats],lcb=diag,behavior_u=u,behavior_temperature=temp,behavior_prob=list(sample.normalized_probabilities),behavior_weights=w.tolist(),chosen=j,conditional_offers=list(s.offer_log.values()),conditional_edges=s.edge_log)
                hint_visits=int(v[seat,hint]) if hint is not None else None
        assert enc[2][j];raw=rival(*a.observation(1-seat));actual=[None,None];actual[seat]=dict(ACTIONS[j]);actual[1-seat]=raw;oldhp=a.match.S.tanks[seat].hp;storm=a.match.S.stormHits[seat];req=bool(FIRE[j]);num=0;clock=[]
        if req:cl=a.clone();clock,num=physics(cl,actual,seat)
        ev=orc.step(a,actual)
        if req:assert cl.native_state_bytes()==a.native_state_bytes()
        hurt=any(x['victim']==seat for x in ev) or a.match.S.tanks[seat].hp<oldhp or a.match.S.stormHits[seat]>storm
        act=dict(tick=root.tick,actual_joint=actual,chosen=j,legal_fire_ids=fireids,request=req,emitted=num,clock=clock,events=ev,injured=hurt,after_state_sha=native(a),hint=hint,hint_visits=hint_visits,behavior_temperature=temp,nonhint_probability=float(1-sample.normalized_probabilities[hint]) if hint is not None else None)
        cache_counts=None if cache is None else {k:cache[k] for k in ('hits','misses')}
    elapsed=(time.perf_counter_ns()-start)/1e6
    return (d,tr,clean_timing(guide),act),dict(elapsed_ms=elapsed,guide_ms=gms,cache=cache_counts)
def verify_archived(result,info,rec,arr):
    d,tr,guide,act=result;i=info['row']
    # Historical compiled ELF byte identity is not reproduced in the restored
    # environment. Keep both hashes explicit, compare every other trace field
    # exactly; both current timing arms still match full current trace/hash.
    cur=json.loads(jd(tr));old=json.loads(jd(rec['search'][i]))
    current_lib=cur['prior'].pop('library_sha256');historical_lib=old['prior'].pop('library_sha256')
    assert len(current_lib)==len(historical_lib)==64 and cur==old
    assert act==clean_timing(rec['actual'][i])
    if info['mode']=='guide':assert guide==clean_timing(rec['guides'][i])
    else:assert guide is None
    assert all(np.array_equal(v,arr[k][i]) for k,v in d.items());return dict(current_root_prior_elf_sha=current_lib,historical_root_prior_elf_sha=historical_lib)
def run(w,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);plan=read(out/'registration.json');assert plan['source']==identity();d=w/'r79-course';reg=read(d/'registration.json');assert sha(d/'registration.json')==ARCHIVE_REG
    cp=w/'r71-isolated-lineage/711228-init.ckpt';assert sha(cp)==BASE;e=NetworkEvaluator(load_checkpoint(cp,expected_config='b2c16').model.eval());assert e.fingerprint==FP
    started=time.monotonic();facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);g=build_graph(p);libs=(build_node_stats(p),build_puct(p),build_fpu(p),build_selection(p),build_recompute(p));lib=compile_at(p/'prior');orc=Oracle(p)
        init_seconds=time.monotonic()-started
        for k,info in enumerate(plan['roots']):
            r=reg['maps'][info['index']];folder=d/f"full-{info['index']}-{info['seat']}-{info['mode']}";st,rec,arr=load_record(folder);assert info['trace_sha']==st['trace_sha'] and info['labels_sha']==st['labels_sha']
            timings=[];fingerprints=[]
            for repeat in range(-1 if k==0 else 0,REPEATS):
                order=(False,True) if (k+repeat)%2==0 else (True,False)
                per={}
                for on in order:
                    t0=time.perf_counter_ns();a,ctx,u=restore(r,info,rec,lib);restore_ms=(time.perf_counter_ns()-t0)/1e6
                    try:
                        result,tm=single(a,info['seat'],info['mode'],e,g,libs,ctx,u,orc,on);provenance=verify_archived(result,info,rec,arr)
                        dd,tr,guide,act=result
                        f=H(b''.join(np.asarray(v).tobytes() for v in dd.values())+jd([tr,guide,act]).encode());fingerprints.append(f)
                        tm.update(restore_ms=restore_ms,**provenance);per['on' if on else 'off']=tm
                    finally:ctx.close()
                assert len(set(fingerprints))==1
                if repeat>=0:timings.append(per)
            if k==0:
                for on in (False,True):
                    a,ctx,u=restore(r,info,rec,lib)
                    prof=cProfile.Profile()
                    try:result,tm=prof.runcall(single,a,info['seat'],info['mode'],e,g,libs,ctx,u,orc,on);verify_archived(result,info,rec,arr)
                    finally:ctx.close()
                    prof.dump_stats(out/f"profile-{'on' if on else 'off'}.pstats")
                    with (out/f"profile-{'on' if on else 'off'}.txt").open('w') as f:pstats.Stats(prof,stream=f).strip_dirs().sort_stats('cumulative').print_stats(30)
            facts.append(dict(root=info,result_sha=fingerprints[0],timings=timings))
            put(out/'partial.json',dict(roots=len(facts),total=len(plan['roots']),facts=facts,init_seconds=init_seconds))
            print('R81_ROOT',k,info['index'],info['seat'],info['tick'],info['own_active'],round(np.median([t['off']['elapsed_ms'] for t in timings]),3),round(np.median([t['on']['elapsed_ms'] for t in timings]),3),flush=True)
    off=[t['off']['elapsed_ms'] for f in facts for t in f['timings']];on=[t['on']['elapsed_ms'] for f in facts for t in f['timings']]
    def quant(v):return dict(count=len(v),sum_ms=float(sum(v)),p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)),max=max(v),over100=sum(x>100 for x in v))
    result=dict(registration_sha=sha(out/'registration.json'),roots=len(facts),repeat=REPEATS,baseline=quant(off),candidate=quant(on),speedup_sum=sum(off)/sum(on),candidate_faster_roots=sum(np.median([t['on']['elapsed_ms'] for t in f['timings']])<np.median([t['off']['elapsed_ms'] for t in f['timings']]) for f in facts),cache_hits=sum(t['on']['cache']['hits'] for f in facts for t in f['timings']),cache_misses=sum(t['on']['cache']['misses'] for f in facts for t in f['timings']),init_seconds=init_seconds,total_wall_seconds=time.monotonic()-started,facts=facts,scope='Archived R79 root parity only, no changed distribution, actual root wall elapsed includes beam and search/actual transition. Not live arena deployment benchmark, no claimed 100ms pass.')
    put(out/'report.json',result);print('R81_REPORT', {k:v for k,v in result.items() if k!='facts'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.workspace,a.out)
    else:run(a.workspace,a.out)
