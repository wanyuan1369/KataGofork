"""Opt-in full 2P experimental selfplay, separate provenance envelope.
No server map, no Baby, no claims of original Go configuration completeness.
"""
import argparse,json,tempfile,hashlib,time,gzip
from pathlib import Path
import numpy as np,torch
from katatank.duel_root_coverage_study import *
from katatank.native_arena import NativeArena
from katatank.nn_features import encode,ACTION_COUNT
from katatank.root_prior_search import RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch
from katatank.duel_root_prior import compile_at
from katatank.policy_target_schema import PROFILE,LCB_PROFILE,snapshot,policy_target,raw_view,validate_targets
from katatank.behavior_temperature import sample_behavior
from katatank.search_data import validate
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.td_targets import build_td,targets
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.trajectory import model_fingerprint
SCHEMA='katatank-integrated-selfplay-envelope-v1'
def plan(i):
    # New authored compact synthetic maps, both combatants start face-to-face.
    width=300+20*i;height=300+10*i
    return dict(map=dict(width=width,height=height,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(width,0),(width,height),(0,height)]]),spawns=[dict(x=100,y=150,angle=0),dict(x=146,y=150,angle=3.141592653589793)],seed=64000+i,root_seeds=[64010+2*i,64011+2*i],action_seeds=[64100+2*i,64101+2*i],budget=4,depth=1,prior_temp=1.1,noise=True,concentration=10.83,mix=.25,behavior_temp=.15,only_below=1.,coverage=EXPERIMENT,cpuct=1.1,profile=LCB_PROFILE,scope='new compact synthetic encounter; no Go turn/area mapping, fixed temperature; original maxTick7200; no Go score, symmetries, subtree bias')
def arena(p):return NativeArena(p['map'],p['spawns'],['scout','scout'],seed=p['seed'])
def weight(row):
    return policy_target(row['search_visits'],row['target_weights'],row['target_priors'],row['target_utilities'],row['legal'],row['target_scales'],behavior_weights=True)
def collect(p,e,graph,libs,lib,out,*,initial_arena=None):
    a=arena(p) if initial_arena is None else initial_arena.clone()
    if initial_arena is not None and (p.get("fork_start")!=a.tick or a.tick<=0 or a.terminal):raise ValueError("explicit verified fork start")
    initial=native_sha(a);rows=[];joint=[];counts=[];off=[0];replay=[];rv=[];traces=[];rg=[np.random.default_rng(s) for s in p['action_seeds']]
    with RootPriorContext(lib,p['root_seeds'],RootPriorConfig(p['prior_temp'],True,p['concentration'],p['mix'])) as ctx:
        while not a.terminal:
            now=time.perf_counter_ns();act=[]
            with GraphTable(graph) as t,RootPriorSimultaneousSearch(t,*libs,e,e.fingerprint.encode(),p['depth'],root_coverage_profile=p['coverage'],policy_target_profile=LCB_PROFILE,cpuct_exploration=p['cpuct'],root_prior=ctx) as s:
                v=s.run(a,p['budget']);diag=[];tar=snapshot(s,v,diagnostics=diag)
                for pair,c in sorted(s.root_joint_visits.items()):joint.append(pair);counts.append(c)
                off.append(len(joint));rv.append([[x['winLossValueAvg'],x['noResultValueAvg']] for x in s.root.stats]);trace=s.root_prior_trace
                for i in range(2):
                    q=np.zeros(ACTION_COUNT,np.float32)
                    for k,arm in s.root.arms[i].items():q[k]=arm.snapshot(i,int(v[i,k]))['winLossValueAvg']
                    d=dict(tick=a.tick,seat=i,search_visits=v[i],search_q_wl=q)
                    d.update(zip(('spatial','global_input','legal','cell','prep'),encode(a,i)));d.update((k,x[i]) for k,x in tar.items())
                    w=weight(d);u=float(rg[i].random());_,r=sample_behavior(w,d['legal'],temperature=p['behavior_temp'],only_below_prob=p['only_below'],known_random_variate=u)
                    assert r.chosen_index is not None;d['chosen']=r.chosen_index;act.append(r.chosen_index)
                    trace['seats'][i].update(behavior_weights=w.tolist(),behavior_prob=list(r.normalized_probabilities),behavior_u=u,chosen=int(r.chosen_index),lcb=diag[i])
                    rows.append(d)
            traces.append(trace);replay.append(act);a.advance([dict(ACTIONS[k]) for k in act])
            trace['actual_joint_ms']=(time.perf_counter_ns()-now)/1e6
            if len(replay)%32==0:
                tmp=out/'partial.tmp'
                with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(dict(terminal=False,root_trace=traces,joint_replay=replay,state_sha=native_sha(a),tick=a.tick),f,separators=(',',':'))
                tmp.replace(out/'partial.json.gz')
                print('joint progress',len(replay),a.tick,flush=True)
    pts,_=a.scores();d={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    d.update(schema='katatank-search-policy-target-v2',source='simultaneous_marginal_search',target_profile=LCB_PROFILE,target_cpuct=p['cpuct'],target_coverage_profile=p['coverage'],seed=p['seed'],playouts=p['budget'],model_fingerprint=e.fingerprint,initial_state_sha256=initial,terminal_state_sha256=native_sha(a),end_tick=a.tick,terminal_points=np.array([pts[i] for i in range(2)],np.float32),root_joint_offsets=np.array(off,np.int64),root_joint_actions=np.array(joint,np.int16),root_joint_counts=np.array(counts,np.int32),joint_replay=np.array(replay,np.int16),root_values=np.array(rv,np.float64))
    # Inner v2 is a learner view ONLY; full external envelope is mandatory for behavior.
    np.savez_compressed(out/'learner-view.npz',**d)
    (out/'trace.json').write_text(json.dumps(dict(schema=SCHEMA,plan=p,source=identity(),model_fingerprint=e.fingerprint,root_trace=traces,learner_sha=sha((out/'learner-view.npz').read_bytes())),separators=(',',':')))
def read_verified(out,lib,*,initial_arena=None):
    e=json.loads((out/'trace.json').read_text());p=e['plan']
    assert e['schema']==SCHEMA and p['noise'] is True and p['profile']==LCB_PROFILE and p['coverage']==EXPERIMENT and p['cpuct']==1.1
    assert e['learner_sha']==sha((out/'learner-view.npz').read_bytes())
    with np.load(out/'learner-view.npz',allow_pickle=False) as z:d={k:z[k].item() if z[k].shape==() else z[k] for k in z.files}
    a=arena(p) if initial_arena is None else initial_arena.clone()
    if initial_arena is not None and (p.get("fork_start")!=a.tick or a.tick<=0 or a.terminal):raise ValueError("explicit verified fork start")
    rg=[np.random.default_rng(s) for s in p['action_seeds']];n=len(d['joint_replay']);assert len(e['root_trace'])==n
    with RootPriorContext(lib,p['root_seeds'],RootPriorConfig(p['prior_temp'],True,p['concentration'],p['mix'])) as ctx:
        row=0
        for j,tr in enumerate(e['root_trace']):
            assert tr['tick']==a.tick and tr['root_call']==j and len(tr['seats'])==2
            raw=np.array([r['raw_normalized'] for r in tr['seats']]);prior,expected=ctx.apply(a,raw)
            for i,r in enumerate(tr['seats']):
                for k,x in expected['seats'][i].items():
                    if r[k]!=x:raise ValueError('prior replay mismatch '+k)
                dd={k:d[k][row] for k in ('search_visits','target_weights','target_priors','target_utilities','legal','target_scales')}
                if not np.array_equal(prior[i],dd['target_priors']):raise ValueError('noised prior mismatch')
                w=weight(dd);u=float(rg[i].random());_,s=sample_behavior(w,dd['legal'],temperature=p['behavior_temp'],only_below_prob=p['only_below'],known_random_variate=u)
                if not np.array_equal(w,r['behavior_weights']) or not np.array_equal(s.normalized_probabilities,r['behavior_prob']) or u!=r['behavior_u'] or s.chosen_index!=r['chosen'] or s.chosen_index!=d['chosen'][row]:raise ValueError('behavior proof mismatch')
                row+=1
            a.advance([dict(ACTIONS[k]) for k in d['joint_replay'][j]])
    trusted=arena(p) if initial_arena is None else initial_arena
    validate(raw_view(d),trusted,e['model_fingerprint'],_behavior=d['chosen'],_fork_start=None if initial_arena is None else p["fork_start"]);validate_targets(d)
    return d
def main(args):
    i=args.index;out=Path(args.out);out.mkdir(exist_ok=False);p=plan(i);(out/'preregister.json').write_text(json.dumps(p,indent=2));torch.set_num_threads(1)
    e=NetworkEvaluator(load_checkpoint(args.checkpoint).model.eval())
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        collect(p,e,g,libs,lib,out);data=read_verified(out,lib);td=targets(build_td(d),data,361)
        torch.manual_seed(640);m=build_model('b2c16');t=TrainerStep(m,8);before=model_fingerprint(m);stats=[]
        for k in range(6):stats.append(t.step(data,td,(np.arange(8)+8*k)%len(td)))
        ck=out/'updated.ckpt';save_checkpoint(t,ck,'b2c16');after=model_fingerprint(load_checkpoint(ck).model);assert before!=after and after==model_fingerprint(m)
        (out/'report.json').write_text(json.dumps(dict(rows=len(td),terminal_tick=data['end_tick'],maxTick=7200,terminal_points=data['terminal_points'].tolist(),trace_sha=sha((out/'trace.json').read_bytes()),checkpoint_sha=sha(ck.read_bytes()),before=before,after=after,steps=stats),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,choices=(0,1),required=True);p.add_argument('--out',required=True);p.add_argument('--checkpoint',required=True);main(p.parse_args())
