"""LCB off/on applied to the same completed wave2 root stats (one search).
No policy/actor changed, no match strength claim.
"""
import argparse,json,tempfile
from pathlib import Path
import numpy as np,torch
from katatank.duel_root_coverage_study import *
from katatank.policy_target_schema import PROFILE,LCB_PROFILE,snapshot
def main(a):
    maps=load_maps(a.maps);root,cs=source_courses(a.courses);reg=json.load(open(a.registration))
    assert reg['feature_schema']==FEATURE_SCHEMA and reg['model_sha']==sha(Path(a.checkpoint).read_bytes()) and reg['map_file_sha']==sha(Path(a.maps).read_bytes()) and reg['course_report_sha']==sha((root/'report.json').read_bytes())
    out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(1);e=NetworkEvaluator(load_checkpoint(a.checkpoint).model.eval())
    chosen=[z for z in reg['entries'] if z['index'] in (0,1) and int(z['course'].split('-')[1])==0];assert len(chosen)==4
    plan=dict(source=identity(),reg_sha=sha(Path(a.registration).read_bytes()),model_sha=reg['model_sha'],entries=chosen,depth=2,budget=32,coverage=EXPERIMENT,cpuct=1.1,leaf_batch=2,scope='earlier own train roots only; same raw stats after search, original C LCB target-only switch')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    reports=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);graph=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        for f in cs:
            entries=[z for z in chosen if z['course']==f['name']]
            if not entries:continue
            states=replay(maps,root,f,ticks={z['tick'] for z in entries})
            for z in entries:
                ar=states[z['tick']];assert native_sha(ar)==z['native_state_sha'] and feature_hash(ar)==z['public_features_sha']
                with GraphTable(graph) as t,WaveSearch(t,*libs,e,e.fingerprint.encode(),2,root_coverage_profile=EXPERIMENT,policy_target_profile=PROFILE,cpuct_exploration=1.1,leaf_batch=2) as s:
                    v=s.run(ar,32);j=sorted(s.root_joint_visits.items());q=[[arm.snapshot(i,int(v[i,k]))['winLossValueAvg'] if (arm:=s.root.arms[i].get(k)) is not None else 0 for k in range(v.shape[1])] for i in range(2)]
                    def evidence():
                        return [(i,k,arm.snapshot(i,int(v[i,k]))) for i,arms in enumerate(s.root.arms) for k,arm in sorted(arms.items())]
                    before=evidence();off=snapshot(s,v,profile=PROFILE);diag=[];on=snapshot(s,v,profile=LCB_PROFILE,diagnostics=diag)
                    assert before==evidence() and j==sorted(s.root_joint_visits.items()) and native_sha(ar)==z['native_state_sha']
                    rng1=np.random.default_rng(73);rng2=np.random.default_rng(73)
                    behavior1=[int(rng1.choice(v.shape[1],p=x/x.sum())) for x in v]
                    behavior2=[int(rng2.choice(v.shape[1],p=x/x.sum())) for x in v];assert behavior1==behavior2
                    rr=dict(root=z,raw=v.tolist(),joint=[[list(p),c] for p,c in j],q=q,stats=before,off={k:x.tolist() for k,x in off.items()},on={k:x.tolist() for k,x in on.items()},diagnostics=diag,raw_sampling_fixture_actions=behavior1,action_note='fixed RNG demonstrative sampling only, no applied behavior or replay change',seats=[])
                    for i in range(2):
                        tv=float(np.abs(off['target_normalized'][i]-on['target_normalized'][i]).sum()/2);di=diag[i]
                        rr['seats'].append(dict(seat=i,tv=tv,changed=bool(tv>1e-10),best_pre=di['best_pre'],best_lcb=di['best_lcb'],nonzero_native_weight_sq=int(np.count_nonzero(on['target_weight_sq'][i])),reason='LCB bonus changes float weights' if di['adjusted']!=di['reduced'] else 'LCB leaves reduced weights unchanged'))
                    reports.append(rr)
    (out/'roots.json').write_text(json.dumps(reports,indent=2));result=dict(plan=plan,roots=len(reports),seats=[dict(course=r['root']['course'],tick=r['root']['tick'],**x) for r in reports for x in r['seats']],evidence_sha=sha((out/'roots.json').read_bytes()));(out/'report.json').write_text(json.dumps(result,indent=2));print(result['seats'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('maps','courses','checkpoint','registration','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
