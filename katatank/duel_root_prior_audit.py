"""Private existing actual generated course evidence, no new games or training."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,torch
from katatank.duel_root_prior import compile_at,Stream
from katatank.root_prior_search import RootPriorConfig,RootPriorContext,RootPriorSimultaneousSearch,RootPriorWaveSearch
from katatank.test_root_prior_search import scalar_alpha
from katatank.duel_2p_train import load_maps
from katatank.native_arena import NativeArena
from katatank.duel_provenance import identity
from katatank.nn_features import encode
from katatank.checkpoint import load_checkpoint
from katatank.simultaneous_search import SimultaneousSearch,NetworkEvaluator
from katatank.synchronous_training import GraphTable,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.wave_search import WaveSearch

def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):return sha(p.read_bytes())
def native_sha(a):
    b,c=a.native_state_bytes();return sha(b+bytes(c))
def features_sha(a):return sha(b''.join(np.asarray(x).tobytes() for i in range(a.n) for x in encode(a,i)))
def main(w,out):
    priorfile=w/'root-coverage-sequential/roots.jsonl'
    reg=json.loads((w/'root-coverage-preregister.json').read_bytes());raw=json.loads((w/'root-coverage-sequential/report.json').read_bytes())
    assert file_sha(priorfile)==raw['rows_sha'] and file_sha(w/'root-coverage-preregister.json')==raw['prereg_sha']
    selected=[r for l in priorfile.read_text().splitlines() if (r:=json.loads(l))['profile']=='baseline' and r['budget']==8]
    assert [r['root'] for r in selected]==reg['entries'] and len(selected)==16
    out.mkdir(exist_ok=False);build=out/'build';lib=compile_at(build)
    cfg=RootPriorConfig(1.25,True)
    seeds=(10732,83721)
    streams=[Stream(lib,s) for s in seeds];duplicate=[Stream(lib,s) for s in seeds]
    rows=[]
    try:
        for row in selected:
            mask=np.array(row['root']['legal'],bool);net=np.array(row['network_prior'])
            records=[]
            for seat in range(2):
                a,b=[st[seat].apply(net[seat],mask[seat],is_root=True,temp=cfg.temperature,noise=cfg.noise,concentration=cfg.concentration,mix=cfg.mix) for st in (streams,duplicate)]
                assert a==b and not np.array(a['root_policy'])[~mask[seat]].any()
                np.testing.assert_allclose(a['alpha_fraction'],scalar_alpha(a['post_temperature'],mask[seat]),rtol=1e-12,atol=1e-15)
                assert abs(sum(a['root_policy'])-1)<2e-6
                records.append(a)
            rows.append(dict(root=row['root'],seats=records))
        calls=[s.noise_calls for s in streams]
    finally:
        for s in streams+duplicate:s.close()
    (out/'recorded-roots.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    # Exactly one existing first selected root; replay its entire source tape.
    r=selected[0];z=r['root'];mp=w/'private-fixtures/used-maps.json';cp=w/'dynamic-window-all-train/report.json';ckpt=w/'dynamic-latency-trained-own-plus-latency/candidate.ckpt'
    assert file_sha(mp)==reg['map_file_sha'] and file_sha(cp)==reg['course_report_sha'] and file_sha(ckpt)==reg['model_sha']
    geo,rr=load_maps(mp)[z['index']];f=next(f for f in json.loads(cp.read_bytes())['facts'] if f['name']==z['course'])
    assert geo==z['map']==f['map']
    a=NativeArena(rr['map'],f['spawns'],['scout','heavy'],seed=f['seed'])
    tape=cp.parent/(f['name']+'-lookahead.json');assert file_sha(tape)==z['tape_sha']
    root=None
    for tick,acts in json.loads(tape.read_bytes()):
        assert tick==a.tick
        if tick==z['tick']:root=a.clone()
        a.advance(acts)
    assert a.terminal and native_sha(a)==f['arms']['lookahead']['terminal_sha']
    assert root is not None and native_sha(root)==z['native_state_sha'] and features_sha(root)==z['public_features_sha']
    torch.set_num_threads(1);e=NetworkEvaluator(load_checkpoint(ckpt).model.eval())
    assert e.fingerprint==raw['model_fingerprint']
    graph=build_graph(build);libs=(build_node_stats(build),build_puct(build),build_fpu(build),build_selection(build),build_recompute(build))
    searches=[]
    # Original network batch method returns independent arrays; record references,
    # their copies and per-state fingerprint. Check they are never mutated.
    old=e.evaluate_batch;seen=[]
    def tracked(arenas):
        ret=old(arenas)
        seen.extend((native_sha(a),p,p.copy()) for a,(_,p) in zip(arenas,ret))
        return ret
    e.evaluate_batch=tracked
    for name,plain,hook,kw in [('sequential',SimultaneousSearch,RootPriorSimultaneousSearch,{}),('wave2',WaveSearch,RootPriorWaveSearch,dict(leaf_batch=2))]:
        for label in ('baseline','identity','noise'):
            seen.clear()
            with GraphTable(graph) as table,RootPriorContext(lib,seeds,cfg if label=='noise' else RootPriorConfig(1.,False)) as ctx:
                s=plain(table,*libs,e,e.fingerprint.encode(),2,**kw) if label=='baseline' else hook(table,*libs,e,e.fingerprint.encode(),2,root_prior=ctx,**kw)
                with s:
                    counts=s.run(root,16);trace=getattr(s,'root_prior_trace',None)
                    child_count=0;child_depths=[]
                    for node in s.nodes.values():
                        if node.depth==0:continue
                        child_count+=1;child_depths.append(node.depth)
                        if node.arena.terminal:continue
                        entries=[p for h,p,_ in seen if h==native_sha(node.arena)]
                        assert entries
                        expect=entries[0].copy()
                        for i in range(len(expect)):
                            if expect[i].sum():expect[i]/=expect[i].sum()
                        np.testing.assert_array_equal(expect,node.priors)
                    assert all(np.array_equal(p,copy) for _,p,copy in seen)
                    assert child_count and max(child_depths)==2
                    legal=np.asarray(z['legal'],bool)
                    assert not counts[~legal].any() and all(counts.sum(1)==16)
                    assert native_sha(root)==z['native_state_sha']
                    assert ctx.root_calls==int(label!='baseline')
                    assert [st.noise_calls for st in ctx.streams]==[int(label=='noise')]*2
                    if label=='noise':
                        for i,t in enumerate(trace['seats']):
                            np.testing.assert_array_equal(t['applied_policy'],s.root.priors[i])
                            np.testing.assert_allclose(t['raw_normalized'],r['network_prior'][i],atol=2e-7)
                    result=dict(path=name,mode=label,counts=counts.tolist(),joint=sorted(s.root_joint_visits.items()),root_policy=s.root.priors.tolist(),trace=trace,child_count=child_count,child_depths=child_depths,network_returns_unchanged=len(seen),root_calls=ctx.root_calls,noise_calls=[st.noise_calls for st in ctx.streams])
                    searches.append(result)
        b,i,n=searches[-3:]
        assert all(b[k]==i[k] for k in ('counts','joint','root_policy'))
        assert b['root_policy']!=n['root_policy']
    doc=dict(source=identity(),checkpoint_sha=file_sha(ckpt),model_fingerprint=e.fingerprint,recorded_roots=16,recorded_noise_calls=calls,recorded_output_sha=file_sha(out/'recorded-roots.jsonl'),raw_input_sha=file_sha(priorfile),library_sha=file_sha(lib),actual_root=z,actual_tape_terminal_verified=True,searches=searches,scope='offline roots only; no new full game, training, deployment, or win claim')
    (out/'report.json').write_text(json.dumps(doc,indent=2));print('ROOT_PRIOR_AUDIT_OK',len(rows),calls,[(s['path'],s['mode'],s['child_count'],s['noise_calls']) for s in searches],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.workspace,a.out)
