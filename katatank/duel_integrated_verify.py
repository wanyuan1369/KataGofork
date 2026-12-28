"""Promote initial envelope to independent integrated schema only after
frozen network recomputation and actual search reruns, not a self-report."""
from katatank.duel_integrated_selfplay import *
from katatank.policy_target_schema import INTEGRATED_SCHEMA
def verify(out,lib,e,g,libs,*,negative=False):
    data=read_verified(out,lib);z=json.loads((out/'trace.json').read_text());p=z['plan']
    assert e.fingerprint==z['model_fingerprint']
    a=arena(p);n=len(data['joint_replay']);checked=[];row=0
    assert np.array_equal(data['search_visits'],data['target_weights']) and np.array_equal(data['search_visits'],data['target_weight_sq'])
    with RootPriorContext(lib,p['root_seeds'],RootPriorConfig(p['prior_temp'],True,p['concentration'],p['mix'])) as ctx:
        for j,tr in enumerate(z['root_trace']):
            _,raw=e(a.clone());raw/=raw.sum(1,keepdims=True)
            if not np.array_equal(raw,np.asarray([r['raw_normalized'] for r in tr['seats']])):raise ValueError('frozen NN prior mismatch')
            if j in {0,n//2,n-1}:
                with GraphTable(g) as t,RootPriorSimultaneousSearch(t,*libs,e,e.fingerprint.encode(),p['depth'],root_coverage_profile=p['coverage'],policy_target_profile=LCB_PROFILE,cpuct_exploration=p['cpuct'],root_prior=ctx) as sr:
                    v=sr.run(a,p['budget']);tar=snapshot(sr,v)
                    for k,x in tar.items():
                        if not np.array_equal(x,data[k][row:row+2]):raise ValueError('actual tree backing mismatch '+k)
                    if not np.array_equal(v,data['search_visits'][row:row+2]):raise ValueError('actual visits mismatch')
                    lo,hi=data['root_joint_offsets'][j:j+2];joint=sorted(sr.root_joint_visits.items())
                    if not np.array_equal([list(x[0]) for x in joint],data['root_joint_actions'][lo:hi]) or not np.array_equal([x[1] for x in joint],data['root_joint_counts'][lo:hi]):raise ValueError('actual joint mismatch')
                    checked.append(j)
            else:ctx.apply(a,raw)
            a.advance([dict(ACTIONS[k]) for k in data['joint_replay'][j]]);row+=2
    data['schema']=INTEGRATED_SCHEMA;validate_targets(data)
    return data,checked
def main(a):
    out=Path(a.out);out.mkdir(exist_ok=False);src=Path(a.source);torch.set_num_threads(1);e=NetworkEvaluator(load_checkpoint(a.checkpoint).model.eval())
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        data,checked=verify(src,lib,e,g,libs);np.savez_compressed(out/'integrated.npz',**data);td=targets(build_td(d),data,361)
        torch.manual_seed(640);m=build_model('b2c16');t=TrainerStep(m,8);before=model_fingerprint(m);steps=[]
        for k in range(6):steps.append(t.step(data,td,(np.arange(8)+8*k)%len(td)))
        ck=out/'updated.ckpt';save_checkpoint(t,ck,'b2c16');after=model_fingerprint(load_checkpoint(ck).model);assert after!=before
        (out/'report.json').write_text(json.dumps(dict(source=identity(),all_nn_roots=len(data['joint_replay']),tree_rerun_roots=checked,rows=len(td),terminal_tick=data['end_tick'],integrated_sha=sha((out/'integrated.npz').read_bytes()),trace_sha=sha((src/'trace.json').read_bytes()),before=before,after=after,checkpoint_sha=sha(ck.read_bytes()),steps=steps),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out','checkpoint'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
