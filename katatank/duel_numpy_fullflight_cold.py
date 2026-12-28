"""Fresh process importing the self-contained local native game library.
Hard 512MiB virtual address space, one logical CPU affinity; quota not applied.
Benchmark actual policy calls incl first request, IPC (not official sandbox).
"""
import argparse,json,os,resource,runpy,subprocess,sys,time,hashlib
from pathlib import Path
def child(module):
    resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20))
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    t=time.perf_counter_ns();ns=runpy.run_path(module);imp=(time.perf_counter_ns()-t)/1e6
    print(json.dumps(dict(ready=True,import_ms=imp,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,affinity=len(os.sched_getaffinity(0)),address_space_limit=resource.getrlimit(resource.RLIMIT_AS)[0])),flush=True)
    for ln in sys.stdin:
        t=time.perf_counter_ns();z=json.loads(ln);p=ns['policy'](z['o'],z['c']);a=ns['ACTIONS'][int(ns['np'].argmax(p))];ms=(time.perf_counter_ns()-t)/1e6
        print(json.dumps(dict(action=a,probabilities=p.tolist(),compute_ms=ms,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
def run(module,samples,out):
    data=json.loads(Path(samples).read_bytes());trials=[]
    for i in range(3):
        for first in data:
            env={'PATH':os.environ.get('PATH',''),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
            t=time.perf_counter_ns();p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--child','--module',module],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
            try:
                line=p.stdout.readline()
                if not line:raise RuntimeError(p.stderr.read()[:1000])
                ready=json.loads(line);boot=(time.perf_counter_ns()-t)/1e6;res=[]
                for key in [first,first,'first-prep','first-battle']+list(data):
                    z=data[key];msg=json.dumps({'o':z['o'],'c':z['c']},separators=(',',':'))
                    t=time.perf_counter_ns();p.stdin.write(msg+'\n');p.stdin.flush();line=p.stdout.readline()
                    if not line:raise RuntimeError(p.stderr.read()[:1000])
                    rr=json.loads(line);wall=(time.perf_counter_ns()-t)/1e6
                    err=max(abs(x-y) for x,y in zip(rr.pop('probabilities'),z['probabilities']))
                    assert rr['action']==z['action'] and err<=1e-5
                    res.append(dict(key=key,tick=z['tick'],kind=z['kind'],ipc_wall_ms=wall,probability_maxerr=err,**rr))
            finally:
                p.stdin.close();p.wait(timeout=15)
            assert p.returncode==0
            trials.append(dict(repetition=i,first=first,process_start_to_ready_ms=boot,**ready,results=res))
    flat=[r for t in trials for r in t['results']]
    r=dict(agent_sha=hashlib.sha256(Path(module).read_bytes()).hexdigest(),samples_sha=hashlib.sha256(Path(samples).read_bytes()).hexdigest(),fresh_processes=len(trials),actual_cpu_affinity=1,cpu_quota_0_5_applied=False,official_sandbox=False,address_space_limit_mib=512,import_max_ms=max(t['import_ms'] for t in trials),startup_max_ms=max(t['process_start_to_ready_ms'] for t in trials),first_call_max_ms=max(t['results'][0]['ipc_wall_ms'] for t in trials),calls=len(flat),over_100=sum(v['ipc_wall_ms']>100 for v in flat),peak_ipc_ms=max(v['ipc_wall_ms'] for v in flat),rss_max_kib=max(v['rss_kib'] for v in flat),trials=trials,scope='Cold module incl native load and weights, first request and warm replay, no prewarming; actual original public input samples plus constructed long certificate control. Local host only; native loading permission/0.5 CPU quota/official gVisor unverified.')
    Path(out).write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='trials'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--child',action='store_true');p.add_argument('--module',required=True);p.add_argument('--samples');p.add_argument('--out');a=p.parse_args()
    if a.child:child(a.module)
    else:run(a.module,a.samples,a.out)
