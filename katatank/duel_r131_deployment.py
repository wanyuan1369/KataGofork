"""Frozen R124 raw no-warmup local standalone and R126 public tape-only diagnostics."""
from katatank.duel_r126_native import *
from katatank.duel_numpy_fullflight_export import public,HEADER,export
from katatank.duel_registered_numpy_actors import validate_local_source
from katatank.duel_standalone_native import Own
from katatank.trajectory import ModelPrior
import runpy,math,time,platform
DIR=BASE/'r131-deployment-retry';WEIGHT='83a948cdff5196753ce1d4cf881144f071b48b39fa58b1ef2e994e0999081f75'
def register():
    DIR.mkdir(exist_ok=False);p,h,fp,nw=models()['no-warm'];assert h==WEIGHT and nw
    r=read(R126/'registration.json');assert digest(R126/'registration.json')=='10c802936df7f67f91f11fed93e158d199f2c813c603534cbe80c8954f6ee365'
    paths=[R126/'no-warm/report.json',R126/'maps.json',R126/'registration.json']+[a for a in sorted((R126/'no-warm').glob('*/*')) if a.name in ('trace.jsonl','result.json')]
    dump(DIR/'registration.json',dict(source=identity(),model_sha=h,model_fp=fp,reference={str(a.relative_to(BASE)):digest(a) for a in paths},scope='cold compiler measurement on actual R126 invalid first-battle observations, then exact own frozen raw NN+V3 public inference standalone, all eight R126 no-warm tapes incl original invalid action, fresh isolated process per sequence. Observation replay only, no new game or opponent execution. One CPU affinity, no 0.5 CPU/container parity. Old R126 invalids immutable.'))
def check():
    r=read(DIR/'registration.json');assert r['source']==identity() and all(digest(BASE/k)==v for k,v in r['reference'].items())
    p,h,fp,nw=models()['no-warm'];assert h==r['model_sha']==WEIGHT and nw
    return p,h,fp
def cold(mode):
    # Single real recorded preparation/first-battle state (both experiment arms), no actual Baby.
    from katatank import duel_flight_oracle as fo
    p,h,fp=check();logs=[];gcc=[];calls=[];oldrun=subprocess.run
    def run(*a,**kw):
        t=time.perf_counter_ns();ret=oldrun(*a,**kw)
        cmd=a[0] if a else kw.get('args')
        if isinstance(cmd,(list,tuple)) and cmd and str(cmd[0])=='gcc':gcc.append(dict(ms=(time.perf_counter_ns()-t)/1e6,kind='flight' if any('flight.c' in str(x) for x in cmd) else 'native-template-or-referee'))
        return ret
    subprocess.run=run
    orig=fo.compiler
    def comp():
        before=orig.cache_info()._asdict();t=time.perf_counter_ns();v=orig();calls.append(dict(before=before,after=orig.cache_info()._asdict(),ms=(time.perf_counter_ns()-t)/1e6));return v
    fo.compiler=comp
    t=time.perf_counter_ns();model=load_checkpoint(p,expected_file_sha256=h,expected_no_lr_warmup=True).model.eval();load_ms=(time.perf_counter_ns()-t)/1e6
    assert model_fingerprint(model)==fp
    row=read(R126/'maps.json')[0];a=new_arena(row);seat=0
    trace=[json.loads(x) for x in (R126/'no-warm/0-0/trace.jsonl').read_text().splitlines()]
    init_compile=0.
    if mode=='precompile':
        t=time.perf_counter_ns();comp();init_compile=(time.perf_counter_ns()-t)/1e6
    for rec in trace:
        assert native_sha(a)==rec['state_before']
        if a.tick in (0,60):
            obs,c=a.observation(seat);t=time.perf_counter_ns();f=encode_public(obs,c);enc_ms=(time.perf_counter_ns()-t)/1e6
            t=time.perf_counter_ns()
            with torch.inference_mode():z=forward(model,*[torch.from_numpy(np.stack([v])) for v in f])[0][0,0].numpy()
            nn_ms=(time.perf_counter_ns()-t)/1e6
            ix=int(z.argmax());assert dict(ACTIONS[ix])==next(j['action'] for j in rec['calls'] if j['seat']==seat)
            logs.append(dict(tick=a.tick,encode_ms=enc_ms,nn_ms=nn_ms,total_compute_ms=enc_ms+nn_ms,compiler_calls=len(calls),action=ix,reference_original_ms=next(j['ms'] for j in rec['calls'] if j['seat']==seat)))
        if not rec['applied']:break
        a.advance(rec['actions'])
    dump(DIR/f'cold-{mode}.json',dict(source=identity(),mode=mode,model_load_ms=load_ms,explicit_init_compile_ms=init_compile,gcc=gcc,compiler=calls,rows=logs,scope='Instrumented same public states only, single fresh CPU process; new clocks not historical cause proof. No new game or Baby.'))
def do_export():
    p,h,fp=check();s,elf=public()
    out=DIR/'R131-own-agent.py';assert not out.exists()
    rep=export(p,out,encoder_source=s,header=HEADER+'\nimport ctypes\n',expected_no_lr_warmup=True)
    b=out.read_bytes();validate_local_source(b);assert len(b)<=10*1024*1024
    assert rep['checkpoint']==h
    dump(DIR/'export-report.json',dict(source=identity(),report=rep,own_native_elf_sha=elf,actor_sha=digest(out),model_fp=fp,limitations='Exact raw original V15 primary head and precompiled public-only V3 virtual referee witness; no runtime gcc/torch/network; local Linux x86_64 test only not official permission or strength.'))
def verify():
    p,h,fp=check();out=DIR/'R131-own-agent.py';r=read(DIR/'export-report.json');assert r['actor_sha']==digest(out)
    m=load_checkpoint(p,expected_file_sha256=h,expected_no_lr_warmup=True).model.eval();prior=ModelPrior(m);assert model_fingerprint(m)==fp
    ex=runpy.run_path(str(out));ref=read(R126/'no-warm/report.json');maps=read(R126/'maps.json')
    rows=[];procs=[]
    with (DIR/'replay.jsonl').open('x',buffering=1) as log:
      for result in ref['facts']:
        key=result['key'];ix=key['index'];seat=key['seat'];a=new_arena(maps[ix]);worker=None;start=time.perf_counter_ns();proc=dict(index=ix,seat=seat,original_valid=result['valid'])
        try:
            try:worker=Own(out,digest(out));proc.update(ready_ms=(time.perf_counter_ns()-start)/1e6,worker_info=worker.info)
            except Exception as e:proc.update(start_error=type(e).__name__,ready_ms=(time.perf_counter_ns()-start)/1e6)
            if worker and proc['ready_ms']>20000:proc['start_error']='startup deadline'
            trace=[json.loads(x) for x in (R126/'no-warm'/f'{ix}-{seat}'/'trace.jsonl').read_text().splitlines()]
            for rec in trace:
                assert a.tick==rec['tick'] and native_sha(a)==rec['state_before']
                saved=next((x for x in rec['calls'] if x['seat']==seat and 'action' in x),None)
                if saved is not None:
                    obs,c=a.observation(seat);assert canon(obs)==saved['public_sha'] and canon(c)==saved['config_sha']
                    f=encode_public(obs,c);g=ex['encode_public'](obs,c)
                    equal=all(np.array_equal(x,y) for x,y in zip(f,g));assert equal
                    pp=prior([f])[0];pn=ex['policy'](obs,c);err=float(np.max(abs(pp-pn)));ai=int(np.argmax(pp));aj=int(np.argmax(pn));assert err<=1e-5 and ai==aj and f[2][ai] and dict(ACTIONS[ai])==saved['action']
                    z=dict(map=ix,seat=seat,tick=a.tick,original_valid=result['valid'],original_applied=rec['applied'],original_ms=saved['ms'],same_features_and_mask=equal,reference_action=ai,probability_error=err,isolated_ms=None)
                    if worker is not None and 'start_error' not in proc and 'call_error' not in proc:
                        t=time.perf_counter_ns()
                        try:
                            answer=worker.call(obs,c);action(answer);elapsed=(time.perf_counter_ns()-t)/1e6
                            z.update(isolated_ms=elapsed,isolated_action=answer,action_equal=answer==saved['action'],over100=elapsed>100)
                            if answer!=saved['action']:proc['call_error']='action mismatch'
                        except Exception as e:
                            z.update(isolated_ms=(time.perf_counter_ns()-t)/1e6,call_error=type(e).__name__);proc['call_error']=type(e).__name__
                    write_line(log,z);rows.append(z)
                if not rec['applied']:break
                a.advance(rec['actions']);assert native_sha(a)==rec['state_after']
            assert native_sha(a)==result['terminal_state_sha']
        finally:
            if worker:worker.close()
        procs.append(proc);dump(DIR/'partial-processes.json',procs);print('R131 trace',ix,seat,len(rows),flush=True)
    timed=[x for x in rows if x['isolated_ms'] is not None];assert len(rows)==sum(x['actual_steps'] for x in ref['facts'])+1
    facts=dict(source=identity(),reg_sha=digest(DIR/'registration.json'),actor_sha=digest(out),model_sha=h,all_retained_observations=len(rows),all_features_and_mask_exact=True,all_reference_action_exact=True,max_probability_error=max(x['probability_error'] for x in rows),started=len(procs),startup_failures=sum('start_error' in x for x in procs),call_failures=sum('call_error' in x for x in procs),timed_calls=len(timed),over100=sum(x['isolated_ms']>100 for x in timed),timing_peak_ms=max((x['isolated_ms'] for x in timed),default=None),first_prep_peak_ms=max((x['isolated_ms'] for x in timed if x['tick']==0),default=None),first_battle_peak_ms=max((x['isolated_ms'] for x in timed if x['tick']==60),default=None),startup_peak_ms=max(x['ready_ms'] for x in procs),processes=procs,logs_sha=digest(DIR/'replay.jsonl'),scope='Only replay retained public observations, never new game/Baby. Exact direct encoder and policy probability parity; isolated actual IPC actions and timings local one CPU affinity,512MiB limit, not site quota/ABI equivalence; original invalids unchanged.')
    dump(DIR/'verify-report.json',facts)
    print({k:v for k,v in facts.items() if k!='processes'})
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    if sys.argv[1]=='cold':cold(sys.argv[2])
    else:{'register':register,'export':do_export,'verify':verify}[sys.argv[1]]()
