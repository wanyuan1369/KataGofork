"""Opt-in existing fast public primitive copying + existing exact root cache."""
from katatank.duel_r135_profile import *
from katatank.duel_public_copy import fast_public_observation
D=BASE/'r135-copy-combo'
def register():
    D.mkdir(exist_ok=False)
    r=read(DIR/'report.json');assert len(r['facts'])==4 and r['registration_sha']==digest(DIR/'registration.json')
    dump(D/'registration.json',dict(source=identity(),previous_report_sha=digest(DIR/'report.json'),previous_registration_sha=digest(DIR/'registration.json'),previous_source=r['source'],same_roots=[f['root'] for f in r['facts']],weight_sha=digest(CP),repetitions=3,arms=['root-cache-default-copy','root-cache-fast-copy'],scope='Only two pre-existing opt-in contexts compared; same four actual R133 roots, original graph/encoder/legal mask/NN/sampling and all output bits unchanged. No new games, no closed metadata, no default changes.'))
def run():
    r=read(D/'registration.json');assert identity()==r['source'] and digest(CP)==r['weight_sha'] and digest(DIR/'report.json')==r['previous_report_sha']
    compiler();m=load_checkpoint(CP,expected_file_sha256=EXPECT,expected_no_lr_warmup=True).model.eval();ev=NetworkEvaluator(m);facts=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));lib=compile_at(d/'prior')
        for ix,s in enumerate(r['same_roots']):
            a,u=restore(s['map'],s['seat'],s['tick']);assert all(s[k]==v for k,v in u.items())
            ev(a);one(a,ev,g,libs,lib,True)
            base=None;results=[]
            for rep in range(3):
                for fast in ([False,True] if rep%2==0 else [True,False]):
                    with fast_public_observation(fast):e,t=one(a,ev,g,libs,lib,True)
                    if base is None:base=e
                    assert canonical(e)==canonical(base)
                    results.append(dict(mode='fast' if fast else 'default',rep=rep,**t))
            prior=read(DIR/f'root{ix}-evidence.json')['proof']
            # Compiled ELF byte SHA may differ across independent build path. Preserve both; compare all other semantic fields.
            def split(x):
                z=json.loads(canonical(x));h=z['root_prior'].pop('library_sha256');return z,h
            x,now=split(base);y,old=split(prior);assert canonical(x)==canonical(y)
            profiles={}
            for fast in (False,True):
                pr=cProfile.Profile()
                with fast_public_observation(fast):e,t=one(a,ev,g,libs,lib,True,pr)
                assert canonical(e)==canonical(base)
                mode='fast' if fast else 'default';profiles[mode]=profile_dump(pr);pr.dump_stats(str(D/f'root{ix}-{mode}.pstats'))
            b=[q['total_ms'] for q in results if q['mode']=='default'];c=[q['total_ms'] for q in results if q['mode']=='fast']
            dump(D/f'root{ix}-evidence.json',dict(root=s,proof_sha=sha(canonical(base)),prior_library_sha=old,current_library_sha=now,exact_all_semantic_fields=True,runs=results,profiles=profiles))
            facts.append(dict(index=ix,root=s,evidence_sha=digest(D/f'root{ix}-evidence.json'),baseline_ms=b,fast_ms=c,profiles=profiles))
            print('R135 combo',ix,b,c,flush=True)
    b=[t for u in facts for t in u['baseline_ms']];c=[t for u in facts for t in u['fast_ms']];counts=[u['root']['source_game_decisions'] for u in facts]
    dump(D/'report.json',dict(source=identity(),registration_sha=digest(D/'registration.json'),facts=facts,mean_default_ms=float(np.mean(b)),mean_fast_ms=float(np.mean(c)),median_default_ms=float(np.median(b)),median_fast_ms=float(np.median(c)),speedup_sum=sum(b)/sum(c),actual_source_roots_range=[min(counts),max(counts)],rough_source_root_multiplier_seconds=[min(c)*min(counts)/1000,max(c)*max(counts)/1000],scope='Only actual four saved roots and two existing contexts. No change in original action/safety policy or live default, no full-game speed claim.'))
if __name__=='__main__':
 import sys
 torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 {'register':register,'run':run}[sys.argv[1]]()
