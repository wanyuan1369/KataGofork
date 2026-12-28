"""Matched original-C roots: coefficient/cpuct factorial, raw vs processed targets.
Training fixture shortened to 68 physical ticks, explicitly not a real game win.
"""
import argparse,json,tempfile,hashlib
from pathlib import Path
from contextlib import contextmanager
import numpy as np,torch
from katatank.duel_root_coverage_study import *
from katatank.policy_target_schema import PROFILE,snapshot,raw_view
from katatank.simultaneous_search import collect_search_game
from katatank.search_data import save,read
from katatank.td_targets import build_td,targets
from katatank.trainer_step import TrainerStep,loss_parts
from katatank.nn_model import build_model
from katatank.trajectory import model_fingerprint

def main(a):
    maps=load_maps(a.maps);root,cs=source_courses(a.courses);reg=json.load(open(a.registration));source=identity()
    if reg['feature_schema']!=FEATURE_SCHEMA or reg['model_sha']!=sha(Path(a.checkpoint).read_bytes()) or reg['map_file_sha']!=sha(Path(a.maps).read_bytes()) or reg['course_report_sha']!=sha((root/'report.json').read_bytes()):raise ValueError('prereg artefact mismatch')
    out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(1)
    e=NetworkEvaluator(load_checkpoint(a.checkpoint).model.eval())
    # bounded fixed factorial chosen before data; two budgets, one path.
    plan=dict(source=source,old_manifest_sha=sha(Path(a.registration).read_bytes()),entries=reg['entries'],coverage=[BASELINE,EXPERIMENT],cpuct=[1.,1.1],budgets=[8,32],depth=2,path='sequential',target_profile=PROFILE,scope='earlier four training geometries, no competition or heldout; historical cross-study geometry reuse as root-coverage map scope')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);graph=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        with (out/'roots.jsonl').open('x',buffering=1) as fp:
            for f in cs:
                es=[z for z in reg['entries'] if z['course']==f['name']];states=replay(maps,root,f,ticks={z['tick'] for z in es})
                for z in es:
                    ar=states[z['tick']];legal=np.asarray(z['legal'],dtype=bool)
                    if native_sha(ar)!=z['native_state_sha'] or feature_hash(ar)!=z['public_features_sha']:raise ValueError('actual root mismatch')
                    for budget in plan['budgets']:
                        for cov in plan['coverage']:
                            for cpuct in plan['cpuct']:
                                with GraphTable(graph) as table,SimultaneousSearch(table,*libs,e,e.fingerprint.encode(),2,root_coverage_profile=cov,policy_target_profile=PROFILE,cpuct_exploration=cpuct) as sr:
                                    v=sr.run(ar,budget);j=sorted(sr.root_joint_visits.items());tar=snapshot(sr,v)
                                    raw=np.zeros_like(v)
                                    for pair,c in j:
                                        for seat,k in enumerate(pair):raw[seat,k]+=c
                                    if not np.array_equal(raw,v) or np.any(v[~legal]) or native_sha(ar)!=z['native_state_sha']:raise ValueError('root accounting')
                                    fp.write(json.dumps(dict(root=z,budget=budget,coverage=cov,cpuct=cpuct,raw=v.tolist(),joint=[[list(p),c] for p,c in j],target={k:x.tolist() for k,x in tar.items()}),separators=(',',':'))+'\n')
        # Real original-C complete truncated exercise on already train map 0, same own source-course spawns.
        f=cs[0];ar=NativeArena(maps[f['index']][1]['map'],f['spawns'],['scout','heavy'],seed=f['seed']);ar.match.S.maxTick=84
        @contextmanager
        def make():
            with GraphTable(graph) as table,SimultaneousSearch(table,*libs,e,e.fingerprint.encode(),2,root_coverage_profile=EXPERIMENT,policy_target_profile=PROFILE,cpuct_exploration=1.1) as sr:yield sr
        data=collect_search_game(ar,e,make,8,17,processed_targets=True);p=out/'truncated-train.npz'
        save(p,data,ar,e.fingerprint);data=read(p,ar,e.fingerprint);td=targets(build_td(d),data,361)
        rows=np.arange(8);changed=np.flatnonzero(np.any(np.abs(data['target_normalized']-data['search_visits']/data['search_visits'].sum(1,keepdims=True))>1e-9,axis=1))
        if len(changed):rows=np.resize(changed,8)
        runs={}
        for name,dd in [('raw',raw_view(data)),('processed',data)]:
            torch.manual_seed(718);model=build_model('b2c16');trainer=TrainerStep(model,8);before=model_fingerprint(model)
            losses=[]
            for _ in range(4):losses.append(trainer.step(dd,td,rows))
            runs[name]=dict(before=before,after=model_fingerprint(model),losses=losses)
        result=dict(source=source,raw_rows=len(data['seat']),changed_rows=len(changed),training_rows=rows.tolist(),actual_end_tick=data['end_tick'],terminal_points=data['terminal_points'].tolist(),scope='truncated fixture only, actual raw RNG sampling retained, not a win or strength test',runs=runs,npz_sha=sha(p.read_bytes()),roots_sha=sha((out/'roots.jsonl').read_bytes()))
        (out/'report.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('maps','courses','checkpoint','registration','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
