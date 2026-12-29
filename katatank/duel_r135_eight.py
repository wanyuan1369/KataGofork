"""Same four archived roots, explicitly different 8-visit depth1/2 budget."""
from katatank.duel_r135_profile import *
from katatank.duel_public_copy import fast_public_observation
D=BASE/'r135-eight-profile'
def register():
    D.mkdir(exist_ok=False)
    old=read(BASE/'r135-copy-combo/report.json');assert len(old['facts'])==4
    dump(D/'registration.json',dict(source=identity(),old_16_combo_sha=digest(BASE/'r135-copy-combo/report.json'),fixed_roots=[x['root'] for x in old['facts']],weight_sha=digest(CP),visits=8,far_depth=1,near_depth=2,cache=True,fast_copy=True,repetitions=3,scope='Explicit independent budget profile, not a search-strength claim or 16-visit equivalence. Same four archived roots only; no game, no closed metadata, no Baby.'))
def run():
    r=read(D/'registration.json');assert r['source']==identity() and digest(CP)==r['weight_sha']
    compiler();m=load_checkpoint(CP,expected_file_sha256=EXPECT,expected_no_lr_warmup=True).model.eval();ev=NetworkEvaluator(m);facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        for i,s in enumerate(r['fixed_roots']):
            a,u=restore(s['map'],s['seat'],s['tick']);assert all(s[k]==v for k,v in u.items())
            depth=1 if s['kind']=='far' else 2
            ev(a)
            with fast_public_observation(True):one(a,ev,g,libs,lib,True,budget=8,depth=depth)
            base=None;ts=[]
            for rep in range(3):
                with fast_public_observation(True):e,t=one(a,ev,g,libs,lib,True,budget=8,depth=depth)
                if base is None:base=e
                assert canonical(e)==canonical(base)
                ts.append(t)
            raw=np.array(base['visits']);proc=np.array(base['target_int16'])
            q=dict(index=i,root=s,depth=depth,budget=8,raw_positive_per_seat=(raw>0).sum(1).tolist(),processed_positive_per_seat=(proc>0).sum(1).tolist(),joint_positive=len(base['joint']),joint_sum=sum(z[1] for z in base['joint']),actual_chosen=base['chosen'],times=ts,proof=base,proof_sha=sha(canonical(base)))
            assert q['joint_sum']==8 and all(raw.sum(1)==8)
            dump(D/f'root{i}-evidence.json',q);facts.append({k:v for k,v in q.items() if k!='proof'})
            print(i,depth,q['raw_positive_per_seat'],q['processed_positive_per_seat'],q['joint_positive'],[x['total_ms'] for x in ts],flush=True)
    b=[u['total_ms'] for z in facts for u in z['times']]
    dump(D/'report.json',dict(source=identity(),registration_sha=digest(D/'registration.json'),facts=facts,mean_actual_root_ms=float(np.mean(b)),median_actual_root_ms=float(np.median(b)),min_root_ms=min(b),max_root_ms=max(b),scope='Fixed 8 visits, depth1 far and depth2 near; each of three repeats within budget exactly equal. No strength claim against previous budget or real deployment.'))
if __name__=='__main__':
 import sys
 torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 {'register':register,'run':run}[sys.argv[1]]()
