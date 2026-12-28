"""No-training feasibility measurement of three ORIGINAL V15 configurations.
Same actual public R73 diagnostic states, one CPU, local timing only.
No new games, no new target generation or model selection by strength.
"""
import argparse,collections,json,math,resource,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_r71_isolated_lineage import read,dump,require,setup
from katatank.duel_provenance import identity
from katatank.nn_model import build_model,forward,verify
from katatank.nn_features import encode_public,FEATURE_SCHEMA,ACTIONS
from katatank.duel_motion_course_pair import arena
from katatank.duel_flight_oracle import compiler
from katatank.duel_r70_fire_coverage import sha,FIRE
from katatank.trajectory import model_fingerprint
from katatank.duel_r74_unit_ab import tensorhash
from katatank.policy_target_schema import CONDITIONAL_SCHEMA,CONDITIONAL_SOURCE,LCB_PROFILE,validate_targets
from katatank.duel_r75_conditional_fit import batch,INDEP
from katatank.trainer_step import loss_parts
CONFIGS=('b2c16','b4c32','b6c96');SEED=711228;PASSES=3
def mem():
 fields={}
 for line in Path('/proc/self/status').read_text().splitlines():
  key=line.split(':',1)[0]
  if key in ('VmRSS','VmHWM','VmSize'):fields[key+'_KiB']=int(line.split()[1])
 return fields
def register(w,out):
 out.mkdir(exist_ok=False);a=w/'r73-encoding-audit';p=w/'r75-guide/full-1-0-guide';r=read(p/'report.json')
 require(FEATURE_SCHEMA=='katatank-public-subcell-v2' and sha(a/'report.json')=='6f1f08b39a1fd11c2954acd2af410817a6378edf04d3e3fb3d16cbfab04656d6' and sha(p/'actual-search.npz')==r['labels_sha'],'known panel/actual labels')
 config=Path(__file__).resolve().parents[1]/'python/katago/train/modelconfigs.py'
 dump(out/'registration.json',dict(source=identity(),profile=FEATURE_SCHEMA,configs=CONFIGS,init_seed=SEED,passes=PASSES,panel_sha=sha(a/'diagnostic-features.npz'),states_sha=sha(a/'states.json'),panel_source_sha=sha(a/'report.json'),target_file_sha=sha(p/'actual-search.npz'),target_report_sha=sha(p/'report.json'),target_rows=list(range(8)),modelconfigs_sha=sha(config),margin_gate='No model selected on performance. Local feasibility suggestion only if all 717 actual public encode+forward+choose calls <=100ms and p99<=50ms. RSS peak recorded separately; actual server=0.5CPU/512MiB + IPC not measured. No strength or official parity claim.',scope='Three same seed original configurations, no optimization. 239 observed R73 diagnostic states with identical public legalized input and action profile, repeated3 for timing not independent state counts. Actual old R75 one-seat true PVT batch8 processed original loss backward compatibility checked without optimizer step. No new games, no Baby or test maps.'))
def run(w,out,name):
 plan=read(out/'registration.json');require(name in CONFIGS and identity()==plan['source'] and FEATURE_SCHEMA==plan['profile'],'fixed plan')
 diag=w/'r73-encoding-audit';require(sha(diag/'diagnostic-features.npz')==plan['panel_sha'] and sha(diag/'states.json')==plan['states_sha'] and sha(diag/'report.json')==plan['panel_source_sha'],'exact panel')
 with np.load(diag/'diagnostic-features.npz',allow_pickle=False) as z:ds={k:z[k].copy() for k in z.files}
 states=read(diag/'states.json');rr=read(diag/'report.json');require(len(states)==len(ds['cell'])==239,'all panel')
 startup=mem();st=time.perf_counter_ns();compiler();compiler_ms=(time.perf_counter_ns()-st)/1e6;after_compiler=mem()
 st=time.perf_counter_ns();torch.manual_seed(SEED);m=build_model(name).eval();build_ms=(time.perf_counter_ns()-st)/1e6;after_model=mem();finger=model_fingerprint(m);params=sum(v.numel() for v in m.parameters());bytes_=sum(v.numel()*v.element_size() for v in m.parameters())
 want=collections.defaultdict(dict)
 for i,s in enumerate(states):want[tuple(s['key'][:4])][s['tick']]=i
 plan73=read(w/'r73-motion-course/plan.json');timings=[];actions={}
 for pass_id in range(PASSES):
  done=set()
  for k,rows in want.items():
   gen,index,seat,mode=k;a=arena(plan73['maps'][index]);file=w/'r73-motion-course'/gen/f'{index}-{seat}-{mode}.json';require(sha(file)==states[next(iter(rows.values()))]['source_sha'],'panel actual tape SHA')
   for tick,acts in read(file)['tape']:
    require(tick==a.tick,'actual tick')
    if tick in rows:
     i=rows[tick];start=time.perf_counter_ns();o,c=a.observation(seat);en=encode_public(o,c)
     with torch.inference_mode():z,_,_=forward(m,*[torch.from_numpy(np.stack([v])) for v in en])
     ix=int(z[0,0].argmax());elapsed=(time.perf_counter_ns()-start)/1e6
     require(en[2][ix] and all(np.array_equal(ds[key][i],v) for key,v in zip(('spatial','global_input','legal','cell','prep'),en)),'same actual legalized input')
     if pass_id==0:actions[i]=ix
     else:require(actions[i]==ix,'repeat deterministic legal argmax')
     timings.append(dict(pass_index=pass_id,row=i,ms=elapsed,action=ix));done.add(i)
    a.advance(acts)
   require(a.terminal,'actual tape terminal')
  require(len(done)==239,'all panel passed')
 # Untimed layer diagnostics; no instrumentation in latency measurement.
 feats=[];trunk=[];outz=[];fc=[];tc=[]
 h1=m.policy_head.conv2p.register_forward_pre_hook(lambda _,a:fc.append(a[0].detach().cpu().numpy()))
 h2=m.policy_head.conv1p.register_forward_pre_hook(lambda _,a:tc.append(a[0].detach().cpu().numpy()))
 with torch.inference_mode():
  for ids in np.array_split(np.arange(239),15):
   fc.clear();tc.clear();z,_,_=forward(m,*[torch.from_numpy(ds[k][ids]) for k in ('spatial','global_input','legal','cell','prep')]);outz.extend(z[:,0].numpy());a=fc[0].reshape(len(ids),m.c_p1,-1);b=tc[0].reshape(len(ids),m.c_trunk,-1);feats.extend(a[np.arange(len(ids)),:,ds['cell'][ids]]);trunk.extend(b[np.arange(len(ids)),:,ds['cell'][ids]])
 h1.remove();h2.remove();z=np.array(outz);f=np.array(feats);t=np.array(trunk);ix=z.argmax(1);require(np.all(ix==np.array([actions[i] for i in range(239)])),'actual batched argmax');legal=ds['legal'];order=[tuple(np.flatnonzero(q)[np.argsort(-v[q],kind='stable')]) for q,v in zip(legal,z)]
 p=m.policy_head.conv2p.weight.detach().numpy()[:len(ACTIONS),:,0,0];err=float(np.max(abs((f@p.T)[legal]-z[legal])));require(err<1e-4,'actual policy reconstruction')
 opposite=[(i,j) for i in range(239) for j in range(i) if states[i]['mask']==states[j]['mask'] and abs(states[i]['bearing'])>=.18 and abs(states[j]['bearing'])>=.18 and states[i]['bearing']*states[j]['bearing']<0]
 examples=[]
 for a,b in rr['candidate_pairs']:
  examples.append(dict(pair=[a,b],actions=[int(ix[a]),int(ix[b])],same_order=order[a]==order[b],bearing=[states[a]['bearing'],states[b]['bearing']],feature_cos=float(np.dot(f[a],f[b])/max(1e-12,np.linalg.norm(f[a])*np.linalg.norm(f[b])))))
 # Original loss compatibility check: true guide data from fixed previously
 # independently inspected full game. Backprop gradients only; NO optimizer.
 root=w/'r75-guide/full-1-0-guide';require(sha(root/'actual-search.npz')==plan['target_file_sha'] and sha(root/'report.json')==plan['target_report_sha'],'old source')
 with np.load(root/'actual-search.npz',allow_pickle=False) as zz:x={k:zz[k].copy() for k in zz.files}
 x.update(schema=CONDITIONAL_SCHEMA,source=CONDITIONAL_SOURCE,hero_seat=0,conditional_mode='guide',corpus_receipt_sha=INDEP,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic');validate_targets(x)
 ids=np.array(plan['target_rows']);bb=batch(x,ids);m.train();parts=loss_parts(m,bb,x['td'][ids],np.arange(len(ids)));loss=.930*parts[0]+.6*parts[1]+.6*parts[2];require(torch.isfinite(loss),'finite actual PVT');loss.backward();grad={k:float(v.grad.detach().norm()) if v.grad is not None else 0. for k,v in m.named_parameters()};require(all(map(math.isfinite,grad.values())) and any(v>0 for v in grad.values()) and model_fingerprint(m)==finger,'finite gradients no updates')
 after_loss=mem();ms=np.array([x['ms'] for x in timings]);q=np.quantile(ms,[.5,.9,.95,.99,1]);report=dict(source=identity(),registration_sha=sha(out/'registration.json'),config=name,model_config=m.config,init_seed=SEED,model_fingerprint=finger,tensor_sha=tensorhash(m),parameter_count=params,parameter_bytes=bytes_,policy_readout_channels=m.c_p1,trunk_channels=m.c_trunk,model_build_ms=build_ms,compiler_ms=compiler_ms,memory=dict(before=startup,after_compiler=after_compiler,after_model=after_model,after_loss=after_loss,process_maxrss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),calls=len(ms),timeout_calls=int(np.count_nonzero(ms>100)),timing_ms=dict(zip(('p50','p90','p95','p99','max'),map(float,q))),feasible_local=bool(ms.max()<=100 and q[3]<=50),distinct_actions=dict(collections.Counter(map(int,ix))),readout_rank=int(np.linalg.matrix_rank(f.astype(np.float64))),trunk_rank=int(np.linalg.matrix_rank(t.astype(np.float64))),positive_channels=(f>0).sum(0).tolist(),readout_max_reconstruction_error=err,same_mask_opposite_bearing_pairs=len(opposite),same_action_pairs=sum(int(ix[a]==ix[b]) for a,b in opposite),same_order_pairs=sum(order[a]==order[b] for a,b in opposite),examples=examples,actual_original_PVT_loss=dict(policy=float(parts[0].detach()),value=float(parts[1].detach()),TD=float(parts[2].detach()),loss=float(loss.detach()),gradient_nonzero=sum(v>0 for v in grad.values()),gradient_L2=grad,parameters_unchanged=True),scope='single thread local isolated process. Compile/load separately; measured each public obs+encode+forward+choose. No IPC/official quota equivalence; no training/game result.')
 dump(out/(name+'-timings.json'),timings);np.savez_compressed(out/(name+'-readout.npz'),features=f,trunk=t,logits=z,action=ix);dump(out/(name+'-report.json'),report);print(name,report['parameter_count'],report['timing_ms'],report['memory']['process_maxrss_KiB'],report['distinct_actions'],report['actual_original_PVT_loss']['gradient_nonzero'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','run'));p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--config',choices=CONFIGS);a=p.parse_args();setup()
 if a.stage=='register':register(a.workspace,a.out)
 else:run(a.workspace,a.out,a.config)
