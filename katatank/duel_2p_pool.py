"""Private, offline, 2P opponent pool. Never submit to an online arena.
Inference consumes only the public seat observation; no hidden search state.
Timing includes the isolated opponent's IPC. This is not gVisor/server parity.
"""
from __future__ import annotations
import argparse,hashlib,json,os,select,signal,subprocess,time
from pathlib import Path
import numpy as np
import torch
from katatank.nn_features import ACTIONS,encode_public
from katatank.trajectory import ModelPrior
from katatank.checkpoint import load_checkpoint
from katatank.duel_2p_train import load_maps,new_arena
from katatank.baby7_worker import FILE_SHA,ELF_SHA
from katatank.native_arena import action
from katatank.duel_provenance import identity,setup_id
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Baby:
    def __init__(self,path):
        if sha(path)!=FILE_SHA:raise ValueError('not the pinned opponent')
        f=Path(__file__).with_name('baby7_worker.py').resolve()
        cmd=['unshare','--user','--map-root-user','--net','bwrap','--unshare-pid','--unshare-ipc','--unshare-uts','--die-with-parent','--new-session','--clearenv']
        for d in ('/usr','/lib','/lib64'):cmd+=['--ro-bind',d,d]
        cmd+=['--proc','/proc','--dev','/dev','--tmpfs','/tmp','--ro-bind',str(Path(path).resolve()),'/opponent.py','--ro-bind',str(f),'/worker.py','--cap-drop','ALL','/usr/bin/prlimit','--as=536870912','--cpu=180','--nproc=24','--nofile=32','--fsize=2097152','--','/usr/bin/python3','-I','-B','/worker.py']
        self.p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,start_new_session=True,bufsize=0,env={'PATH':'/usr/bin:/bin'})
        try:
            os.set_blocking(self.p.stdin.fileno(),False)
            self.info=self.recv(20)
            if self.info!=dict(file=FILE_SHA,library=ELF_SHA,native=True,clock=True,budget_ms=15.):raise RuntimeError('attestation')
        except BaseException:self.close();raise
    def recv(self,ttl):
        until=time.monotonic()+ttl;b=b''
        while len(b)<=4096:
            if not select.select([self.p.stdout],[],[],max(0,until-time.monotonic()))[0]:raise TimeoutError('opponent IPC')
            s=os.read(self.p.stdout.fileno(),4096)
            if not s:raise RuntimeError('opponent exited, no fallback accepted')
            b+=s
            if b.endswith(b'\n'):return json.loads(b)
        raise ValueError('invalid response')
    def call(self,o,c):
        # Buffered write must send the complete observation.
        packet=(json.dumps([o,c],separators=(',',':'),allow_nan=False)+'\n').encode()
        if len(packet)>1024*1024:raise ValueError('observation too large')
        view=memoryview(packet);end=time.monotonic()+.5
        while view:
            if not select.select([],[self.p.stdin],[],max(0.,end-time.monotonic()))[1]:raise TimeoutError('opponent input')
            try:n=os.write(self.p.stdin.fileno(),view)
            except BlockingIOError:continue
            if n<=0:raise RuntimeError('opponent input closed')
            view=view[n:]
        return self.recv(max(0.,end-time.monotonic()))
    def close(self):
        if self.p.poll() is None:
            try:os.killpg(self.p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        self.p.wait(timeout=2)
        self.p.stdin.close();self.p.stdout.close()
def play(model,row,hero,path,seed,stochastic=False,collect=False,fixed_scout=False):
    a=new_arena(row);policy=ModelPrior(model);rng=np.random.default_rng(seed)
    metrics={'outcome':'invalid','seat':hero,'peak_ms':[0.,0.],'calls':[0,0],'invalid':None,'tick':0}
    path_rows=[];trace=hashlib.sha256()
    try:b=Baby(path)
    except (RuntimeError,ValueError,OSError,TimeoutError) as error:
        metrics['invalid']={'seat':1-hero,'reason':'start:'+type(error).__name__,'tick':0};return metrics,[]
    try:
        metrics['opponent']=b.info
        while not a.terminal:
            moves=[None,None]
            for seat in range(2):
                o,c=a.observation(seat);t=time.perf_counter()
                try:
                    if seat==hero:
                        if fixed_scout and o["phase"]=="preparation":moves[seat]={}
                        else:
                            state=encode_public(o,c);p=policy([state])[0]
                            choice=int(rng.choice(len(p),p=p/p.sum())) if stochastic else int(np.argmax(p))
                            moves[seat]=ACTIONS[choice]
                    else:moves[seat]=b.call(o,c)
                    action(moves[seat])
                except Exception as e:
                    metrics['invalid']={'seat':seat,'reason':type(e).__name__,'tick':a.tick};return metrics,[]
                elapsed=(time.perf_counter()-t)*1000;metrics['peak_ms'][seat]=max(metrics['peak_ms'][seat],elapsed);metrics['calls'][seat]+=1
                if elapsed>100:
                    metrics['invalid']={'seat':seat,'reason':'deadline','ms':elapsed,'tick':a.tick};return metrics,[]
            trace.update(json.dumps(moves,separators=(',',':'),sort_keys=True).encode()+b'\n')
            if collect:path_rows.append([a.tick,moves])
            a.advance(moves);metrics['tick']=a.tick
        raw,changes=a.native_state_bytes();metrics['terminal_state_sha256']=hashlib.sha256(raw+bytes(changes)).hexdigest()
        pts,rr=a.scores();v=pts[hero]
        metrics.update(outcome='win' if v==100 else 'loss' if v==0 else 'draw',scores=[pts[i] for i in range(2)],trace_sha256=trace.hexdigest(),native_fallback_frames=0)
        return metrics,path_rows
    finally:b.close()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('maps','opponent','checkpoint','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--start',type=int,required=True);p.add_argument('--count',type=int,required=True)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--profile-ablation',action='store_true',help='Explicitly evaluate a checkpoint under a different public action mask; never an unchanged-policy result.')
    p.add_argument('--fixed-scout',action='store_true')
    p.add_argument('--learning-arm',choices=['root-only','root-plus-own'])
    args=p.parse_args()
    if not 1<=args.threads<=8:raise ValueError("CPU budget")
    torch.set_num_threads(args.threads)
    t=load_checkpoint(args.checkpoint,allow_v17=True);model=t.model.eval();allrows=load_maps(args.maps)
    selected=allrows[args.start:args.start+args.count];used=set(t.state.get('tank_train_maps',[]))|set(t.state.get('tank_opponent_train_maps',[]))
    if args.start<0 or len(selected)!=args.count or args.count<1 or any(g in used for g,_ in selected):raise ValueError('evaluation map overlap or range')
    code=identity()
    trained_profile=t.state.get('tank_fire_profile','unrestricted')
    if trained_profile!=code['fire_profile'] and not args.profile_ablation:raise ValueError('profile mismatch; abstain or explicitly label ablation')
    from katatank.nn_features import FEATURE_SCHEMA
    from katatank.duel_learning_binding import binding as learning_binding,tape_binding,FEATURE,FIRE,WEIGHTS
    bind=None
    if args.learning_arm is not None:
        if not args.fixed_scout or FEATURE_SCHEMA!=FEATURE or code['fire_profile']!=FIRE or trained_profile!=FIRE or args.profile_ablation or sha(args.checkpoint)!=WEIGHTS[args.learning_arm] or code['dirty'] or args.threads!=1 or args.start!=0 or args.count!=8:raise ValueError('strict learning inference configuration')
        bind=learning_binding(sha(args.checkpoint),code,args.learning_arm)
    folder=Path(str(args.out)+'.tapes');folder.mkdir(exist_ok=False)
    with open(args.out,'x',buffering=1) as f:
        for g,row in selected:
            for seat in (0,1):
                result,tape=play(model,row,seat,args.opponent,0,collect=True,fixed_scout=args.fixed_scout)
                result.update(map_sha256=g,model_sha256=sha(args.checkpoint),seed=row['seed'])
                result.update(source=code,training_profile=trained_profile,profile_ablation=trained_profile!=code['fire_profile'],setup_sha256=setup_id(row),trained_geometry=sorted(used))
                if bind is not None:result.update(policy_binding=bind,feature_schema=FEATURE_SCHEMA,prep_profile='fixed-scout',learning_arm=args.learning_arm)
                if result['outcome']!='invalid':
                    tfile=folder/(g+'-'+str(seat)+'.json')
                    tfile.write_text(json.dumps(tape,separators=(',',':')));result['tape_file_sha256']=sha(tfile)
                    if bind is not None:result['tape_policy_sha256']=tape_binding(bind,result['tape_file_sha256'],result['trace_sha256'])
                print(json.dumps(result,allow_nan=False),file=f,flush=True)
if __name__=='__main__':main()
