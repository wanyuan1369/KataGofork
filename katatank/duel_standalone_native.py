"""Ordinary known development only. Both participants in distinct networkless
namespaces; newly launched per game, no compiler or repeated-process warming.
A one-thread BLAS setting and 512MiB RLIMIT_AS are not the website's 0.5 CPU.
"""
import argparse,collections,hashlib,json,os,signal,subprocess,time
from pathlib import Path
from katatank.duel_2p_pool import Baby,sha,load_maps,new_arena,FILE_SHA,ELF_SHA
from katatank.duel_provenance import identity,setup_id
from katatank.duel_development_roster import require,SCOPE
from katatank.native_arena import action
class Own(Baby):
 def __init__(self,src,fp):
  f=Path(__file__).with_name('standalone_match_worker.py').resolve()
  cmd=['unshare','--user','--map-root-user','--net','bwrap','--unshare-pid','--unshare-ipc','--unshare-uts','--die-with-parent','--new-session','--clearenv']
  for d in ('/usr','/lib','/lib64'):cmd+=['--ro-bind',d,d]
  for k,v in [('OPENBLAS_NUM_THREADS','1'),('OMP_NUM_THREADS','1'),('MKL_NUM_THREADS','1'),('LD_LIBRARY_PATH','/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack')]:cmd+=['--setenv',k,v]
  cmd+=['--proc','/proc','--dev','/dev','--tmpfs','/tmp','--ro-bind',str(Path(src).resolve()),'/agent.py','--ro-bind',str(f),'/worker.py','--cap-drop','ALL','/usr/bin/prlimit','--as=536870912','--cpu=180','--nproc=24','--nofile=32','--fsize=2097152','--','/usr/bin/python3','-I','-B','/worker.py',fp]
  self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True,bufsize=0,env={'PATH':'/usr/bin:/bin'})
  try:
   os.set_blocking(self.p.stdin.fileno(),False);self.info=self.recv(20)
   if not self.info['ready'] or self.info['sha']!=fp or self.info['limit']!=536870912:raise ValueError('wrong actor')
  except BaseException:self.close();raise
def run(a):
 out=Path(a.out);out.mkdir(exist_ok=False);g=identity();m=load_maps(a.maps);keys=[(h,setup_id(r),r['seed'],s) for h,r in m for s in (0,1)];roster=require(SCOPE,keys);exp=json.loads(Path(a.export_report).read_bytes());fp=sha(a.actor);need=exp['source_sha256'];assert fp==need and exp['profile']==g['fire_profile'] and exp['checkpoint']==a.weight_sha and sha(a.opponent)==FILE_SHA and not g['dirty']
 assert sorted(k[0] for k in keys)==sorted(z[0] for z in json.loads(Path(a.prior_reg).read_bytes())['keys'])
 reg=dict(keys=keys,roster=roster,actor_sha=fp,weight_sha=a.weight_sha,opponent=[FILE_SHA,ELF_SHA],export_report_sha=sha(a.export_report),maps_sha=sha(a.maps),reference_registration=sha(a.prior_reg),code=g,scope='one fresh own standalone and native Baby per game; wall time from immediately before encoding public JSON+IPC through decoded response/action validation; no site submission, no 0.5 CPU quota / gVisor parity',limit_ms=100,import_budget_sec=20)
 (out/'registration.json').write_text(json.dumps(reg,indent=2)+'\n');L=out/'ordinary.jsonl';folder=out/'ordinary.jsonl.tapes';folder.mkdir()
 with L.open('x',buffering=1) as f:
  for h,r in m:
   for s in (0,1):
    a0=new_arena(r);o=t=None;trace=hashlib.sha256();tp=[];peak=[0.,0.];calls=[0,0]
    z=dict(source=g,seat=s,seed=r['seed'],setup_sha256=setup_id(r),map_sha256=h,model_sha256=a.weight_sha,standalone_sha256=fp,outcome='invalid',tick=0,invalid=None)
    who=s
    try:
     at=time.monotonic();o=Own(a.actor,fp);z['own_ready_ms']=(time.monotonic()-at)*1000;z['own_process']=o.info
     who=1-s;at=time.monotonic();t=Baby(a.opponent);z['opponent_ready_ms']=(time.monotonic()-at)*1000;z['opponent']=t.info
     for j in ('own_ready_ms','opponent_ready_ms'):
      if z[j]>20000:raise TimeoutError('startup 20 seconds')
     first=[]
     while not a0.terminal:
      acts=[]
      for who in (0,1):
       obs,c=a0.observation(who);at=time.monotonic();raw=(o if who==s else t).call(obs,c);action(raw);ms=(time.monotonic()-at)*1000
       if who==s and a0.tick in (0,60):first.append([a0.tick,ms])
       peak[who]=max(peak[who],ms);calls[who]+=1
       if ms>100:z['invalid']=dict(reason='deadline',seat=who,ms=ms,tick=a0.tick);raise TimeoutError('step')
       acts.append(raw)
      trace.update(json.dumps(acts,sort_keys=True,separators=(',',':')).encode()+b'\n');tp.append([a0.tick,acts]);a0.advance(acts)
     point,_=a0.scores();state,e=a0.native_state_bytes();z.update(outcome={100:'win',50:'draw',0:'loss'}[point[s]],scores=[point[i] for i in (0,1)],native_fallback_frames=0,terminal_state_sha256=hashlib.sha256(state+bytes(e)).hexdigest(),trace_sha256=trace.hexdigest())
    except Exception as x:
     if z['invalid'] is None:z['invalid']=dict(reason=type(x).__name__,tick=a0.tick,seat=who)
    finally:
     for p in (o,t):
      if p:p.close()
    p=folder/(h+'-'+str(s)+'.json');p.write_text(json.dumps(tp,separators=(',',':')));z.update(tape_file_sha256=sha(p),tape_complete=z['outcome']!='invalid',calls=calls,peak_ms=peak,tick=a0.tick,first_action_latencies=first if o and t else []);print(json.dumps(z,separators=(',',':')),file=f,flush=True);print(s,h[:8],z['outcome'],z['invalid'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('actor','weight-sha','maps','opponent','out','export-report','prior-reg'):p.add_argument('--'+k,required=True)
 run(p.parse_args())
