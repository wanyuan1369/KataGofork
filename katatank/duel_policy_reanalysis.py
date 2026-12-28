"""Opt-in true full own-teacher off-policy reanalysis. No sampled action or RNG
probability claimed; exact continuous teacher tape remains separate from MCTS.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_root_coverage_study import *
from katatank.policy_target_schema import *
from katatank.nn_model import build_model
from katatank.nn_features import encode,ACTION_COUNT
from katatank.td_targets import build_td,targets
from katatank.trainer_step import TrainerStep
from katatank.trajectory import model_fingerprint
def verify_archive(data,initial):
    validate_targets(data)
    assert data["schema"]==OFF_POLICY_SCHEMA and data["source"]==OFF_SOURCE
    a=initial.clone();assert native_sha(a)==data["initial_state_sha256"]
    tape=data["behavior_tape_json"];assert sha(tape.encode())==data["behavior_sha256"]
    active=[];row=0
    for k,(tick,acts) in enumerate(json.loads(tape)):
        assert tick==a.tick and not a.terminal
        live=np.array([bool(x.alive) for x in a.match.S.tanks[:a.n]]);active.append(live)
        got=np.zeros((a.n,ACTION_COUNT),np.int32)
        lo,hi=data["root_joint_offsets"][k:k+2]
        joint=data["root_joint_actions"][lo:hi];counts=data["root_joint_counts"][lo:hi]
        assert counts.sum()==data["playouts"] and (counts>0).all() and len(set(map(tuple,joint.tolist())))==len(joint)
        for pair,c in zip(joint,counts):
            for i,p in enumerate(pair):
                if live[i]:
                    assert 0<=p<ACTION_COUNT and encode(a,i)[2][p]
                    got[i,p]+=c
                else:assert p==-1
        for i in np.flatnonzero(live):
            assert data["tick"][row]==a.tick and data["seat"][row]==i and np.array_equal(got[i],data["search_visits"][row])
            for name,val in zip(("spatial","global_input","legal","cell","prep"),encode(a,i)):
                assert np.array_equal(val,data[name][row])
            row+=1
        a.advance(acts)
    assert np.array_equal(active,data["behavior_active"]) and row==len(data["seat"]) and a.terminal and a.tick==data["end_tick"] and native_sha(a)==data["terminal_state_sha256"]
    pts,_=a.scores();assert np.array_equal([pts[i] for i in range(a.n)],data["terminal_points"])
    assert np.isfinite(data["search_q_wl"]).all() and np.all(np.abs(data["search_q_wl"])<=1) and np.all(data["search_q_wl"][data["search_visits"]==0]==0)
    return data
def collect(e,graph,libs,a,tape):
    ar=a.clone();rows=[];joint=[];jc=[];offset=[0];values=[];active=[]
    for tick,acts in json.loads(tape):
        assert tick==ar.tick and not ar.terminal
        live=np.array([bool(x.alive) for x in ar.match.S.tanks[:ar.n]])
        active.append(live)
        with GraphTable(graph) as table,SimultaneousSearch(table,*libs,e,e.fingerprint.encode(),2,root_coverage_profile=EXPERIMENT,policy_target_profile=PROFILE,cpuct_exploration=1.1) as sr:
            v=sr.run(ar,8);tar=snapshot(sr,v)
            for pair,c in sorted(sr.root_joint_visits.items()):joint.append(pair);jc.append(c)
            offset.append(len(joint));values.append([[x['winLossValueAvg'],x['noResultValueAvg']] for x in sr.root.stats])
            for i in np.flatnonzero(live):
                q=np.zeros(ACTION_COUNT,np.float32)
                for k,arm in sr.root.arms[i].items():q[k]=arm.snapshot(i,0)['winLossValueAvg']
                d=dict(tick=tick,seat=i,search_visits=v[i],search_q_wl=q)
                d.update(zip(("spatial","global_input","legal","cell","prep"),encode(ar,i)))
                d.update((k,x[i]) for k,x in tar.items());rows.append(d)
        ar.advance(acts)
    assert ar.terminal
    pts,_=ar.scores()
    data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    data.update(schema=OFF_POLICY_SCHEMA,source=OFF_SOURCE,target_profile=PROFILE,target_cpuct=1.1,target_coverage_profile=EXPERIMENT,model_fingerprint=e.fingerprint,playouts=8,initial_state_sha256=native_sha(a),end_tick=ar.tick,terminal_state_sha256=native_sha(ar),behavior_tape_json=tape,behavior_sha256=sha(tape.encode()),behavior_active=np.asarray(active),root_joint_actions=np.asarray(joint,np.int16),root_joint_counts=np.asarray(jc,np.int32),root_joint_offsets=np.asarray(offset,np.int64),root_values=np.asarray(values,np.float64),terminal_points=np.asarray([pts[i] for i in range(ar.n)],np.float32))
    return verify_archive(data,a)
def main(a):
    maps=load_maps(a.maps);root,cs=source_courses(a.courses);out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(1)
    e=NetworkEvaluator(load_checkpoint(a.checkpoint).model.eval())
    fs=[f for f in cs if f['index'] in (0,1) and int(f['name'].split('-')[1])==0];assert len(fs)==2
    plan=dict(source=identity(),course_sha=sha((root/'report.json').read_bytes()),maps_sha=sha(Path(a.maps).read_bytes()),model_sha=sha(Path(a.checkpoint).read_bytes()),courses=[dict(name=f['name'],map=f['map'],tape_sha=f['arms']['lookahead']['tape_sha'],terminal_sha=f['arms']['lookahead']['terminal_sha']) for f in fs],scope='two earlier train-course maps, full original-C teacher tape; both seats reanalysis, no heldout or wins claimed')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);graph=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));tdlib=build_td(d)
        records=[];chunks=[];tds=[]
        for f in fs:
            geo,r=maps[f['index']];assert geo==f['map'];ar=NativeArena(r['map'],f['spawns'],['scout','heavy'],seed=f['seed'])
            tape=(root/f"{f['name']}-lookahead.json").read_text();fact=f['arms']['lookahead']
            assert sha(tape.encode())==fact['tape_sha']
            data=collect(e,graph,libs,ar,tape);assert data["terminal_state_sha256"]==fact["terminal_sha"]
            p=out/(f["name"]+'.npz');np.savez_compressed(p,**data)
            with np.load(p,allow_pickle=False) as z:
                data={k:(z[k].item() if z[k].shape==() else z[k]) for k in z.files}
            verify_archive(data,ar);td=targets(tdlib,data,361);chunks.append(data);tds.append(td)
            m=len(data["seat"]);v=data["search_visits"];changed=np.flatnonzero(np.any(np.abs(data["target_normalized"]-v/v.sum(1,keepdims=True))>1e-9,axis=1))
            records.append(dict(course=f['name'],rows=m,decision_count=len(data['behavior_active']),terminal_tick=data['end_tick'],maxTick=int(ar.match.S.maxTick),terminal_points=data['terminal_points'].tolist(),changed_rows=len(changed),npz_sha=sha(p.read_bytes())))
        # Same fresh initial weights, deterministic fixed cycle over two complete datasets.
        runs={}
        for mode in ('raw','processed'):
            torch.manual_seed(617);model=build_model('b2c16');trainer=TrainerStep(model,8);before=model_fingerprint(model);logs=[]
            for step in range(12):
                i=step%2;data=chunks[i];rows=(np.arange(8)+8*(step//2))%len(data['seat']);td=tds[i]
                dd={**data,'schema':OFF_RAW_SCHEMA} if mode=='raw' else data
                metrics=trainer.step(dd,td,rows);grads=sum(float(p.grad.detach().square().sum()) for p in model.parameters() if p.grad is not None)**.5
                logs.append(dict(course=records[i]['course'],rows=rows.tolist(),metrics=metrics,gradient_l2=grads))
            p=out/(mode+'-weights.pt');torch.save(model.state_dict(),p)
            runs[mode]=dict(initial_model=before,final_model=model_fingerprint(model),weight_sha=sha(p.read_bytes()),steps=logs)
        report=dict(plan=plan,records=records,runs=runs,scope='full teacher reanalysis: actual terminal outcome from teacher, not policy from studied search; no strength test, no fabricated action/RNG')
        (out/'report.json').write_text(json.dumps(report,indent=2));print(records,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('maps','courses','checkpoint','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
