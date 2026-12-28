"""Actual continued generation: resume teacher with original optimizer/SWA.
New own train geometry; full collector and exact independent tree verifier."""
from katatank.duel_integrated_verify import *
from katatank.checkpoint import optimizer_digest
from katatank.policy_target_schema import INTEGRATED_SCHEMA
def maps_hash(p):
    return sha(json.dumps(p['map'],sort_keys=True,separators=(',',':')).encode())
def main(a):
    out=Path(a.out);out.mkdir(exist_ok=False);repo=Path(a.prior);torch.set_num_threads(1)
    old=Path(a.checkpoint);sha_old=sha(old.read_bytes())
    assert sha_old=='1e812127ef3e1f9f60d5e4a8b5f958da013d958a78569dc63102f7d44e2b2eeb'
    chunks=[];facts=[]
    for i in (0,1):
        p=repo/f'r64-verified-{i}';r=json.loads((p/'report.json').read_text());q=repo/f'r64-full-game-{i}';z=json.loads((q/'trace.json').read_text())
        assert r['integrated_sha']==sha((p/'integrated.npz').read_bytes()) and r['trace_sha']==sha((q/'trace.json').read_bytes())
        with np.load(p/'integrated.npz',allow_pickle=False) as f:d={k:f[k].item() if f[k].shape==() else f[k] for k in f.files}
        assert d['schema']==INTEGRATED_SCHEMA and d['model_fingerprint']==z['model_fingerprint'];validate_targets(d);chunks.append(d)
        facts.append(dict(source_report_sha=sha((p/'report.json').read_bytes()),data_sha=r['integrated_sha'],trace_sha=r['trace_sha'],map_sha=maps_hash(z['plan']),terminal_points=d['terminal_points'].tolist()))
    p=plan(2);assert maps_hash(p) not in {x['map_sha'] for x in facts}
    steps=[dict(source=k%2,rows=((np.arange(8)+8*(k//2))%42).tolist()) for k in range(12)]
    pre=dict(source=identity(),teacher_sha=sha_old,old_data=facts,steps=steps,next_game=p,new_map_sha=maps_hash(p),scope='continue actual teacher optimizer/SWA, 12 fixed updates, no external/heldout map, no match results claimed')
    (out/'preregister.json').write_text(json.dumps(pre,indent=2))
    t=load_checkpoint(old,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD')
    before=dict(samples=t.state['global_step_samples'],model=model_fingerprint(t.model),optimizer=optimizer_digest(t.optimizer.state_dict()),swa=model_fingerprint(t.swa_model),swa_count=int(t.swa_model.n_averaged),swa_accum=t.state['swa_sample_accum'])
    assert before['samples']==5760 and all(d['model_fingerprint']==before['model'] for d in chunks)
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);tdlib=build_td(d);td=[targets(tdlib,x,361) for x in chunks];metrics=[]
        for s in steps:metrics.append(t.step(chunks[s['source']],td[s['source']],np.asarray(s['rows'])))
        t.state['tank_train_maps']=sorted(set(t.state.get('tank_train_maps',[]))|{x['map_sha'] for x in facts})
        ck=out/'continued.ckpt';save_checkpoint(t,ck,'b2c16')
        r=load_checkpoint(ck,expected_config='b2c16',expected_batch=8,expected_optimizer='SGD')
        after=dict(samples=r.state['global_step_samples'],model=model_fingerprint(r.model),optimizer=optimizer_digest(r.optimizer.state_dict()),swa=model_fingerprint(r.swa_model),swa_count=int(r.swa_model.n_averaged),swa_accum=r.state['swa_sample_accum'])
        assert after['samples']==before['samples']+96 and after['swa_count']==before['swa_count']+1 and after['model']!=before['model'] and after['optimizer']!=before['optimizer'] and after['swa']!=before['swa']
        (out/'continued-report.json').write_text(json.dumps(dict(before=before,after=after,metrics=metrics,checkpoint_sha=sha(ck.read_bytes()),history=r.state['tank_train_maps']),indent=2))
        game=out/'next-game';game.mkdir();g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        e=NetworkEvaluator(r.model.eval());collect(p,e,g,libs,lib,game);data,checks=verify(game,lib,e,g,libs);assert data['model_fingerprint']==after['model'];np.savez_compressed(game/'integrated.npz',**data)
        result=dict(pre=pre,before=before,after=after,metrics=metrics,checkpoint_sha=sha(ck.read_bytes()),next_game=dict(rows=len(data['seat']),terminal_tick=data['end_tick'],points=data['terminal_points'].tolist(),model=data['model_fingerprint'],all_nn_roots=len(data['joint_replay']),tree_rerun_roots=checks,trace_sha=sha((game/'trace.json').read_bytes()),data_sha=sha((game/'integrated.npz').read_bytes())))
        (out/'report.json').write_text(json.dumps(result,indent=2));print(result['next_game'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('prior','checkpoint','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
