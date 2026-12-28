"""Bounded R65 entrypoint. Exact frozen R64 three-course re-collection.
This protects this explicit training command only, not generic loss_parts.
"""
from katatank.duel_integrated_verify import *
from katatank.trainer_step import TrainerStep
from katatank.play_selection_lcb import ChildStats
from katatank.checkpoint import optimizer_digest
from katatank.duel_integrated_generation import maps_hash
import shutil
TEACHER='1e812127ef3e1f9f60d5e4a8b5f958da013d958a78569dc63102f7d44e2b2eeb'
CHILD='d51017619704236a5b78a80ece8188a45e739625f1c0178852c9309317398b6a'
TRACE=('75a3dcde110457802dd3f1357bdf01014110dfb51ab0ff355f47b50407164874','778a3f1e65ca8c110a1896891fdf5a6f5a26db5e83ea0087000957fc3e6b8501','e1f4a34d014b3436d51cdd397026a88e210633d8564ef8624163c3045ccffd53')
SOURCE=('d4dacb7d','d4dacb7d','48acfbdc')
def equivalent(orig,regen,lib):
    # Both envelopes independently recompute raw C behavior, original RNG and
    # target numerics before checking all tree data against actual re-search.
    x=read_verified(orig,lib);y=read_verified(regen,lib)
    if set(x)!=set(y):raise ValueError('full array key mismatch')
    for k,v in y.items():
        if not np.array_equal(v,x[k]):raise ValueError('full tree array mismatch '+k)
    z=json.loads((orig/'trace.json').read_text());zz=json.loads((regen/'trace.json').read_text())
    for k in ('schema','plan','model_fingerprint'):
        if z[k]!=zz[k]:raise ValueError('full native root trace mismatch '+k)
    # The compiled helper binary is path-dependent; preserve both actual
    # build SHA values, compare every numerical/seed/trace field verbatim.
    strip=lambda t:[{k:v for k,v in r.items() if k!='library_sha256'} for r in t]
    if strip(z['root_trace'])!=strip(zz['root_trace']):raise ValueError('full native root trace mismatch excluding build bytes')
    return x
def tamper(orig,regen,lib,out):
    # j=5 is deliberately outside former 0/10/20 checks. Coherent moments and
    # target recomputed; for visited action(s), regenerate LCB + behavior.
    z=json.loads((orig/'trace.json').read_text());x=read_verified(orig,lib)
    row=10;j=5;i=0;v=x['search_visits'][row];k=int(np.flatnonzero(v)[0]);u=x['target_utilities'][row]
    # shift equal to tiny amount to avoid changing actual sampled behavior.
    u[k]=0 if abs(u[k])>.00001 else .00001
    x['target_utility_sq'][row,k]=u[k]**2
    kids=[ChildStats(int(v[b]),int(v[b]),float(x['target_weights'][row,b]),float(x['target_weight_sq'][row,b]),float(u[b]),float(x['target_utility_sq'][row,b]),0.,0.) for b in np.flatnonzero(v)]
    diag={};q,h=policy_target(v,x['target_weights'][row],x['target_priors'][row],u,x['legal'][row],x['target_scales'][row],lcb=True,lcb_children=kids,seat=i,lcb_diagnostics=diag)
    x['target_int16'][row]=q;x['target_normalized'][row]=h
    r=z['root_trace'][j]['seats'][i];r['lcb']=diag
    w=weight({k:x[k][row] for k in ('search_visits','target_weights','target_priors','target_utilities','legal','target_scales')})
    _,s=sample_behavior(w,x['legal'][row],temperature=z['plan']['behavior_temp'],only_below_prob=z['plan']['only_below'],known_random_variate=r['behavior_u'])
    if s.chosen_index!=r['chosen']:raise RuntimeError('tamper unexpectedly changes actual action')
    r['behavior_weights']=w.tolist();r['behavior_prob']=list(s.normalized_probabilities)
    out.mkdir();np.savez_compressed(out/'learner-view.npz',**x);z['learner_sha']=sha((out/'learner-view.npz').read_bytes());(out/'trace.json').write_text(json.dumps(z,separators=(',',':')))
    # Key proof: old internal validation accepts updated moments/labels/probabilities.
    read_verified(out,lib)
    try:equivalent(out,regen,lib)
    except ValueError as ex:return dict(root=j,seat=i,internal_accepts=True,full_recompute_rejected=True,reason=str(ex),tampered_trace_sha=sha((out/'trace.json').read_bytes()),actual_tree_trace_sha=sha((regen/'trace.json').read_bytes()))
    raise RuntimeError('coordinated tamper not rejected')
def main(a):
    W=Path(a.prior);out=Path(a.out);out.mkdir(exist_ok=False);torch.set_num_threads(1)
    jobs=[(W/'r64-full-game-0',W/'dynamic-latency-trained-own-plus-latency/candidate.ckpt'),(W/'r64-full-game-1',W/'dynamic-latency-trained-own-plus-latency/candidate.ckpt'),(W/'r64-generation/next-game',W/'r64-generation/continued.ckpt')]
    auth=dict(source=identity(),teacher_sha=TEACHER,child_sha=CHILD,original_trace_sha=TRACE,collector_source_prefix=SOURCE,scope='fixed three known R64 own training games; no independent competition',plans=[plan(i) for i in range(3)])
    (out/'authority-plan.json').write_text(json.dumps(auth,indent=2))
    facts=[];data=[];negative=None
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        for i,(orig,ck) in enumerate(jobs):
            assert sha(ck.read_bytes())==(TEACHER if i<2 else CHILD) and sha((orig/'trace.json').read_bytes())==TRACE[i]
            z=json.loads((orig/'trace.json').read_text())
            assert z['source']['commit'].startswith(SOURCE[i]) and not z['source']['dirty'] and z['plan']==plan(i)
            e=NetworkEvaluator(load_checkpoint(ck).model.eval());assert e.fingerprint==z['model_fingerprint']
            regen=out/f'recomputed-{i}';regen.mkdir();collect(plan(i),e,g,libs,lib,regen)
            x=equivalent(orig,regen,lib);x['schema']=INTEGRATED_SCHEMA;validate_targets(x);data.append(x)
            facts.append(dict(i=i,roots=len(x['joint_replay']),rows=len(x['seat']),terminal_tick=x['end_tick'],trace_sha=TRACE[i],regen_trace_sha=sha((regen/'trace.json').read_bytes()),model=e.fingerprint,checkpoint_sha=sha(ck.read_bytes())))
            facts[-1]['root_library_sha_original']=z['root_trace'][0]['library_sha256'];facts[-1]['root_library_sha_recompiled']=json.loads((regen/'trace.json').read_text())['root_trace'][0]['library_sha256']
            print('FULL_TREE_VERIFIED',facts[-1],flush=True)
            if i==0:negative=tamper(orig,regen,lib,out/'coordinated-tamper')
        # Entry may reach TrainerStep only after all frozen raw trees and negative
        # controls pass. Keep old generic learner unchanged (explicit boundary).
        assert len(facts)==3 and sum(f['roots'] for f in facts)==63 and negative['full_recompute_rejected']
        t=load_checkpoint(jobs[0][1],expected_config='b2c16',expected_batch=8);before=model_fingerprint(t.model);td=targets(build_td(d),data[0],361)
        metrics=t.step(data[0],td,np.arange(8));after=model_fingerprint(t.model);assert before!=after
        result=dict(authority=auth,facts=facts,negative=negative,train=dict(before=before,after=after,metrics=metrics,entry='duel_integrated_authority only; generic loss_parts remains unprotected'),scope='full re-collection equality; only exact three known receipts, no external strength')
        (out/'report.json').write_text(json.dumps(result,indent=2));print('TRAIN_VERIFIED',metrics,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',required=True);p.add_argument('--out',required=True);main(p.parse_args())
