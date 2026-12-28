"""One-variable rank reuse within a single immutable offline beam candidate.
R81 exact encoder-cache enabled for BOTH arms. Actual R79 archived root
replay and old semantic trace checks, not new gameplay or deployment.
"""
import argparse,cProfile,pstats,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r81_encode_perf import *
MAIN='742a598ac8741b3137866e44aa72dbab1bf171b85dec1e4037d2d5818ae4c7cd'
SUPP='07b69f2d375737bc0c2f48e9def45169a0285fdba077c7023ceaebc6e8a812c7'
R81_DERIVED='ca2b53081a373433e14f3000d30ede25e5fe5ebbe52d192425ec5293067f6ea5'
R81_SUPP_REPORT='a38799a06d3b3dfc655fe20cdd6b9364114f76f15a0135c1ac6ce2bccd0f248f'
REPEAT=3
def register(w,out):
    q=w/'r81-perf-retry';out.mkdir(exist_ok=False)
    assert [sha(q/k) for k in ('registration.json','supplement-registration.json','report-derived.json','supplement-report.json')]==[MAIN,SUPP,R81_DERIVED,R81_SUPP_REPORT]
    p=read(q/'registration.json');s=read(q/'supplement-registration.json');m=read(q/'report-derived.json');t=read(q/'supplement-report.json')
    assert len(p['roots'])==24 and len(s['roots'])==22 and len(m['facts'])==24 and len(t['facts'])==23
    assert p['roots']==[x['root'] for x in m['facts']] and s['roots']==[x['root'] for x in t['facts'][:-1]]
    roots=[dict(**x,root_group='initial') for x in p['roots']]+[dict(**x,root_group='first-actual-fire-window') for x in s['roots']]
    assert len({(x['map'],x['seat'],x['tick']) for x in roots})==46
    put(out/'registration.json',dict(source=identity(),r81_main_reg=MAIN,r81_supp_reg=SUPP,r81_report=R81_DERIVED,r81_supp_report=R81_SUPP_REPORT,archive_reg=ARCHIVE_REG,archive_report=ARCHIVE_REPORT,checkpoint_sha=BASE,model_fingerprint=FP,roots=roots,repeat=REPEAT,one_variable='Both encoder cache ON. Baseline recomputes rank(ar,seat,fixed initial hp) in key; variant reuses float already stored at creation of exact unmutated child. No cross-state memo, no changed rank formula/ordering/action/mask/RNG/physics/response. Terminal score read-only, candidate clone never advanced in place; next expansions clone. Only repeated pure calculation removed.',order='Alternating baseline/candidate per root and each repeat; one warm pair before all timing; separately profile first initial and first fire-window root, not included in timing. Restoring exact archived prefix and RNG excluded equally and timed separately.',agreement='Compare full current trace SHA including current prior ELF, actual PVT/visit/processed/Q/root values/beam score+edges+order/conditioned offers/edges/actual action and emission+events+native successor exact; archived same semantics all fields except recorded historical ELF SHA independently retained, as R81; timing keys not compared. No new games.',scope='All existing 24 initial+22 first-real-window guide roots, no selection, one thread, 3 pairs each. Pure optional offline generation optimization; no 100ms deployment claim.'))
    print('R88_REGISTER',len(roots),flush=True)
def fp(result):
    a,b,c,d=result;return H(b''.join(np.asarray(v).tobytes() for v in a.values())+jd([b,c,d]).encode())
def quant(v):
    return dict(count=len(v),sum_ms=float(sum(v)),p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)),max=float(max(v)),over100=int(sum(t>100 for t in v)))
def run(w,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);plan=read(out/'registration.json');assert identity()==plan['source'];d=w/'r79-course';reg=read(d/'registration.json');assert sha(d/'registration.json')==ARCHIVE_REG
    cp=w/'r71-isolated-lineage/711228-init.ckpt';assert sha(cp)==BASE;e=NetworkEvaluator(load_checkpoint(cp,expected_config='b2c16').model.eval());assert e.fingerprint==FP
    start=time.monotonic();facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);g=build_graph(p);libs=(build_node_stats(p),build_puct(p),build_fpu(p),build_selection(p),build_recompute(p));lib=compile_at(p/'prior');orc=Oracle(p);init_seconds=time.monotonic()-start
        for k,info in enumerate(plan['roots']):
            r=reg['maps'][info['index']];p0=d/f"full-{info['index']}-{info['seat']}-guide";st,rec,arr=load_record(p0);assert info['trace_sha']==st['trace_sha'] and info['labels_sha']==st['labels_sha']
            timings=[];hashes=[]
            for repeat in range(-1 if k==0 else 0,REPEAT):
                order=(False,True) if (k+repeat)%2==0 else (True,False);pair={}
                for reuse in order:
                    t0=time.perf_counter_ns();a,ctx,u=restore(r,info,rec,lib);restore_ms=(time.perf_counter_ns()-t0)/1e6
                    with ctx:
                        result,tm=single(a,info['seat'],'guide',e,g,libs,ctx,u,orc,True,reuse_rank=reuse)
                        receipt=verify_archived(result,info,rec,arr);hashes.append(fp(result));tm.update(restore_ms=restore_ms,**receipt);pair['reuse' if reuse else 'baseline']=tm
                assert len(set(hashes))==1 and pair['reuse']['cache']==pair['baseline']['cache']
                if repeat>=0:timings.append(pair)
            if k in (0,24):
                for reuse in (False,True):
                    a,ctx,u=restore(r,info,rec,lib);prof=cProfile.Profile()
                    with ctx:
                        result,_=prof.runcall(single,a,info['seat'],'guide',e,g,libs,ctx,u,orc,True,reuse_rank=reuse);verify_archived(result,info,rec,arr);assert fp(result)==hashes[0]
                    name=f"profile-{info['root_group']}-{'reuse' if reuse else 'baseline'}"
                    prof.dump_stats(out/(name+'.pstats'))
                    with (out/(name+'.txt')).open('w') as f:pstats.Stats(prof,stream=f).strip_dirs().sort_stats('cumulative').print_stats(30)
            facts.append(dict(root=info,result_sha=hashes[0],actual_request=rec['actual'][info['row']]['request'],actual_emitted=rec['actual'][info['row']]['emitted'],timings=timings))
            put(out/'partial.json',dict(roots=len(facts),expected=len(plan['roots']),facts=facts,init_seconds=init_seconds))
            print('R88_ROOT',k,info['root_group'],info['index'],info['seat'],info['tick'],round(np.median([x['baseline']['elapsed_ms'] for x in timings]),3),round(np.median([x['reuse']['elapsed_ms'] for x in timings]),3),flush=True)
    def stats(rows):
        base=[p['baseline']['elapsed_ms'] for f in rows for p in f['timings']];reuse=[p['reuse']['elapsed_ms'] for f in rows for p in f['timings']]
        gb=[p['baseline']['guide_ms'] for f in rows for p in f['timings']];gr=[p['reuse']['guide_ms'] for f in rows for p in f['timings']]
        return dict(roots=len(rows),baseline=quant(base),candidate=quant(reuse),speedup_sum=sum(base)/sum(reuse),guide_baseline=quant(gb),guide_candidate=quant(gr),guide_speedup=sum(gb)/sum(gr),candidate_faster_roots=int(sum(np.median([p['reuse']['elapsed_ms'] for p in f['timings']])<np.median([p['baseline']['elapsed_ms'] for p in f['timings']]) for f in rows)),actual_requests=sum(f['actual_request'] for f in rows),actual_emits=sum(f['actual_emitted'] for f in rows))
    summary={'all':stats(facts),'initial':stats(facts[:24]),'first-actual-fire-window':stats(facts[24:])}
    put(out/'report.json',dict(registration_sha=sha(out/'registration.json'),partial_sha=sha(out/'partial.json'),summary=summary,init_seconds=init_seconds,total_wall_seconds=time.monotonic()-start,scope='Actual archived root equivalent offline computation; current root prior ELF compared between arms, historical ELF difference explicitly retained. Full wall time includes root features, beam, MCTS and actual next step; all >100 retained. Not live policy result.',facts=facts))
    print('R88_REPORT',summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=('register','run'),required=True);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();(register if a.phase=='register' else run)(a.workspace,a.out)
