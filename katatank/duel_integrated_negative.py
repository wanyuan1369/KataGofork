"""Negative controls based on the actual frozen complete 2P receipt."""
from katatank.duel_integrated_verify import *
import shutil
from katatank.play_selection_lcb import ChildStats
def main(a):
    src=Path(a.source);out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(1);e=NetworkEvaluator(load_checkpoint(a.checkpoint).model.eval())
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior');base=read_verified(src,lib)
        trace=json.loads((src/'trace.json').read_text());results=[]
        for name in ('omit_noise','omit_lcb','omit_behavior','illegal_prior','target_as_behavior','fake_tinted','recomputed_utility'):
            p=d/name;p.mkdir();shutil.copy(src/'learner-view.npz',p/'learner-view.npz');z=json.loads(json.dumps(trace))
            t=z['root_trace'][0]['seats'][0]
            if name=='omit_noise':del t['root_policy']
            elif name=='omit_lcb':
                # Actual LCB-labelled archive missing native weighted square statistics.
                vals={k:v for k,v in base.items() if k!='target_weight_sq'};np.savez_compressed(p/'learner-view.npz',**vals)
                z['learner_sha']=sha((p/'learner-view.npz').read_bytes())
            elif name=='omit_behavior':del t['behavior_prob']
            elif name=='illegal_prior':
                k=t['legal'].index(False);t['raw_normalized'][k]=.01
            elif name=='target_as_behavior':
                # Select a real strongly diverging behavior/label row, never invent a root.
                delta=np.abs(np.array([r['behavior_weights'] for q in z['root_trace'] for r in q['seats']])-base['target_int16']).sum(1)
                row=int(np.argmax(delta));assert delta[row]>0
                t=z['root_trace'][row//2]['seats'][row%2];t['behavior_weights']=base['target_int16'][row].astype(float).tolist()
            elif name=='fake_tinted':t['post_temperature']=t['raw'][:]
            else:
                # Choose a real single-visited arm in first root, modify both moment
                # values and regenerate policy label; behavior unchanged because one arm.
                vals={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in base.items()}
                row=next((i for i in (0,1) if np.count_nonzero(vals['search_visits'][i])==1),None)
                if row is None:row=0
                v=vals['search_visits'][row];k=int(np.flatnonzero(v)[0])
                u=vals['target_utilities'][row];u[k]=0. if abs(u[k])>.001 else .001
                vals['target_utility_sq'][row,k]=u[k]**2
                children=[ChildStats(int(v[j]),int(v[j]),float(vals['target_weights'][row,j]),float(vals['target_weight_sq'][row,j]),float(u[j]),float(vals['target_utility_sq'][row,j]),0.,0.) for j in np.flatnonzero(v)]
                q,h=policy_target(v,vals['target_weights'][row],vals['target_priors'][row],u,vals['legal'][row],vals['target_scales'][row],lcb=True,lcb_children=children,seat=int(vals['seat'][row]));vals['target_int16'][row]=q;vals['target_normalized'][row]=h
                np.savez_compressed(p/'learner-view.npz',**vals);z['learner_sha']=sha((p/'learner-view.npz').read_bytes())
            (p/'trace.json').write_text(json.dumps(z))
            try:verify(p,lib,e,g,libs)
            except Exception as ex:results.append(dict(name=name,rejected=True,error=type(ex).__name__,detail=str(ex)))
            else:raise RuntimeError('negative accepted '+name)
        # Physical HP/alive course on original C; no real world inference.
        ar=arena(trace['plan']);timeline=[]
        for j,act in enumerate(base['joint_replay']):
            ar.advance([dict(ACTIONS[k]) for k in act]);timeline.append(dict(tick=ar.tick,players=[dict(alive=bool(x.alive),hp=int(x.hp)) for x in ar.match.S.tanks[:2]]))
        (out/'report.json').write_text(json.dumps(dict(results=results,timeline=timeline),indent=2));print(results)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out','checkpoint'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
