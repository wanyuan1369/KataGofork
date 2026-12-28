"""Cold process cost of public standalone agent. One logical CPU, 512 MiB
virtual address space. This does NOT create a 0.5 CPU quota/gVisor or infer
server equivalence. Include JSON exchange time in measured local requests.
"""
import argparse,json,os,resource,runpy,subprocess,sys,time
from pathlib import Path
def child(module):
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,512<<20));os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 t=time.perf_counter_ns();ns=runpy.run_path(module);print(json.dumps(dict(ready=True,import_ms=(time.perf_counter_ns()-t)/1e6,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
 for ln in sys.stdin:
  payload=json.loads(ln);t=time.perf_counter_ns();a=ns['agent'](payload['o'],payload['c']);print(json.dumps(dict(action=a,compute_ms=(time.perf_counter_ns()-t)/1e6,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
def run(module,samples,out):
 import hashlib
 obs=json.loads(Path(samples).read_bytes());trials=[]
 for family in ('normal','stage-near'):
  for repetition in range(3):
   env={'PATH':os.environ.get('PATH',''),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
   t=time.perf_counter_ns();proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--child','--module',module],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
   try:
    line=proc.stdout.readline()
    if not line:raise RuntimeError(proc.stderr.read()[:480])
    ready=json.loads(line);ready_wall=(time.perf_counter_ns()-t)/1e6;items=[]
    for phase in ('prep','battle','battle'):
     z=obs[family+'-'+phase];msg=json.dumps({'o':z['o'],'c':z['c']},separators=(',',':'))
     t=time.perf_counter_ns();proc.stdin.write(msg+'\n');proc.stdin.flush();response=json.loads(proc.stdout.readline());wall=(time.perf_counter_ns()-t)/1e6
     assert response['action']==z['action'];items.append(dict(phase=phase,tick=z['tick'],ipc_wall_ms=wall,**response))
    trials.append(dict(category=family,repetition=repetition,process_start_to_ready_ms=ready_wall,**ready,samples=items))
   finally:
    proc.stdin.close();proc.wait(timeout=10)
   assert proc.returncode==0
 r=dict(agent_sha256=hashlib.sha256(Path(module).read_bytes()).hexdigest(),public_input_file_sha256=hashlib.sha256(Path(samples).read_bytes()).hexdigest(),fresh_processes=len(trials),memory_address_space_limit_mib=512,actual_cpu_affinity_count=1,cpu_quota_0_5_applied=False,official_gvisor=False,cold_max_process_to_ready_ms=max(z['process_start_to_ready_ms'] for z in trials),initial_import_max_ms=max(z['import_ms'] for z in trials),first_preparation_max_ipc_ms=max(z['samples'][0]['ipc_wall_ms'] for z in trials),first_battle_max_ipc_ms=max(z['samples'][1]['ipc_wall_ms'] for z in trials),max_rss_kib=max(v['rss_kib'] for z in trials for v in z['samples']),trials=trials,limitations='Two pairs of retained real public inputs, not an exact reproduction of a missing timeout tape; request IPC includes inbound JSON encode already completed; not server-equivalent. No new games or compilation.')
 Path(out).write_text(json.dumps(r,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('trials','limitations')})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--module',required=True);p.add_argument('--samples');p.add_argument('--out');p.add_argument('--child',action='store_true');a=p.parse_args()
 if a.child:child(a.module)
 else:
  if Path(a.out).exists():raise ValueError('immutable')
  run(a.module,a.samples,a.out)
