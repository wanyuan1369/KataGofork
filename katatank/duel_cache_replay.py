"""Performance-only exact-action regression on retained complete public decision tapes.

Both arms receive the same observation from a native referee replay, with
separate stateful Guides and shared immutable checkpoint. No opponent code is
executed here, no action tape changed, and no inference of live opponent
response. Time includes encode/model/Guide/action validation; excludes replay,
comparisons, output I/O, compile and initialization. Alternating arm order
reduces warmup/order bias; cache-disabled arm uses original function paths.
"""
import argparse,collections,hashlib,json,math,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_2p_train import load_maps,new_arena
from katatank.duel_provenance import identity,setup_id
from katatank.duel_2p_pool import sha
from katatank.duel_flight_oracle import compiler
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import ModelPrior
from katatank.nn_features import encode_public
from katatank.duel_public_guide import Guide
from katatank.duel_decision_cache import DecisionFireCache
from katatank.native_arena import action
from katatank.duel_performance_binding import HISTORICAL_SHA,HISTORICAL_COMMIT,HISTORICAL_VALID,HISTORICAL_DECISIONS

def digest(x):return hashlib.sha256(x).hexdigest()
def stats(a):
    a=np.asarray(a)
    return dict(n=len(a),p50_ms=float(np.percentile(a,50)),p95_ms=float(np.percentile(a,95)),p99_ms=float(np.percentile(a,99)),max_ms=float(a.max()),mean_ms=float(a.mean()),over100=int((a>100).sum()))
def measure(o,c,g,model,use):
    start=time.perf_counter_ns();short=long=0
    if use:
        with DecisionFireCache(o,c) as cache:
            enc=encode_public(o,c,cache);prior=model([enc])[0];act=g.choose(o,c,prior,cache);short=cache.short_hits;long=cache.long_hits
    else:
        enc=encode_public(o,c);prior=model([enc])[0];act=g.choose(o,c,prior)
    action(act)
    return enc,prior,act,(time.perf_counter_ns()-start)/1e6,short,long
def run(args):
    source=identity();torch.set_num_threads(1)
    if source['fire_profile']!='locked-flight-2p-v3' or source['dirty']:raise ValueError('freeze v3 code for replay')
    maps=dict(load_maps(args.maps));p=Path(args.log)
    old=list(map(json.loads,p.read_text().splitlines()))
    if len(old)!=16 or sha(p)!=HISTORICAL_SHA:raise ValueError('historical S5Q2 immutable log mismatch')
    keys={(r['map_sha256'],r['seat']) for r in old}
    if len(keys)!=16 or len(maps)!=8 or keys!={(g,seat) for g in maps for seat in (0,1)}:raise ValueError('historical predeclared keys')
    for r in old:
        if r['setup_sha256']!=setup_id(maps[r['map_sha256']]) or r['seed']!=maps[r['map_sha256']]['seed'] or r['source']['commit']!=HISTORICAL_COMMIT or r['source']['dirty'] is not False or r['model_sha256']!=sha(args.checkpoint):raise ValueError('historical binding')
    out=Path(args.out);out.mkdir(exist_ok=False)
    at=time.perf_counter_ns();compiler();compile_ms=(time.perf_counter_ns()-at)/1e6
    at=time.perf_counter_ns();t=load_checkpoint(args.checkpoint);model=ModelPrior(t.model);load_ms=(time.perf_counter_ns()-at)/1e6
    facts=[];all_old=[];all_new=[];mismatches=[];n=0
    with (out/'decisions.jsonl').open('x') as fh:
        for r in old:
            seat=r['seat'];g=r['map_sha256']
            if r['outcome']=='invalid':
                facts.append(dict(map=g,seat=seat,original_invalid=r['invalid']));continue
            if r['source']['commit']!='c17d9e06061fadad44c4c77c8af822a5142405cd' or r['source']['dirty'] or r['source']['fire_profile']!=source['fire_profile'] or r['model_sha256']!=sha(args.checkpoint):raise ValueError('baseline mismatch')
            tape_path=Path(str(p)+'.tapes')/(g+'-'+str(seat)+'.json');raw=tape_path.read_bytes()
            if digest(raw)!=r['tape_file_sha256'] or setup_id(maps[g])!=r['setup_sha256']:raise ValueError('tape or setup hash')
            tape=json.loads(raw);a=new_arena(maps[g]);guides=[Guide('sniper'),Guide('sniper')];h=hashlib.sha256()
            t0=[];t1=[];short_hits=long_hits=ng=0;errs=0
            for tick,moves in tape:
                if a.tick!=tick or a.terminal:raise ValueError('bad tape sequence')
                o,c=a.observation(seat)
                result={}
                for use in ((False,True) if n%2==0 else (True,False)):
                    result[use]=measure(o,c,guides[int(use)],model,use)
                old_enc,old_p,old_a,old_ms,_,_=result[False];new_enc,new_p,new_a,new_ms,sh,lo=result[True]
                enc_equal=all(np.array_equal(old_enc[i],new_enc[i]) for i in range(len(old_enc)))
                prior_equal=np.array_equal(old_p,new_p)
                ok=enc_equal and prior_equal and old_a==new_a==moves[seat]
                if not ok:
                    bad=dict(map=g,seat=seat,tick=tick,enc_equal=enc_equal,prior_equal=prior_equal,original_action=moves[seat],uncached_action=old_a,cached_action=new_a)
                    mismatches.append(bad);errs+=1
                fh.write(json.dumps(dict(map=g,seat=seat,tick=tick,identical=ok,encoded_equal=enc_equal,prior_equal=prior_equal,recorded_action=moves[seat],uncached_action=old_a,cached_action=new_a,uncached_ms=old_ms,cached_ms=new_ms,short_hits=sh,long_hits=lo,cold_first_decision=not ng))+'\n')
                n+=1;ng+=1;t0.append(old_ms);t1.append(new_ms);short_hits+=sh;long_hits+=lo
                h.update(json.dumps(moves,separators=(',',':'),sort_keys=True).encode()+b'\n');a.advance(moves)
            raw,changes=a.native_state_bytes()
            if not a.terminal or h.hexdigest()!=r['trace_sha256'] or digest(raw+bytes(changes))!=r['terminal_state_sha256']:raise ValueError('tape terminal mismatch')
            facts.append(dict(map=g,seat=seat,decisions=ng,uncached=stats(t0),cached=stats(t1),short_hits=short_hits,long_hits=long_hits,mismatch_count=errs,original_tape_sha256=r['tape_file_sha256'],cold_first_uncached_ms=t0[0],cold_first_cached_ms=t1[0]))
            all_old.extend(t0);all_new.extend(t1)
    report=dict(schema='katatank-cache-performance-v1',scope='exact S5Q2 retained decisions; replay only; not live response or official timing',source=source,baseline_sha256=sha(p),checkpoint_sha256=sha(args.checkpoint),compile_ms=compile_ms,model_load_ms=load_ms,decisions=n,valid_games=sum('decisions' in x for x in facts),uncached=stats(all_old),cached=stats(all_new),uncached_without_first_per_game=stats([x['uncached_ms'] for x in map(json.loads,(out/'decisions.jsonl').read_text().splitlines()) if not x['cold_first_decision']]),cached_without_first_per_game=stats([x['cached_ms'] for x in map(json.loads,(out/'decisions.jsonl').read_text().splitlines()) if not x['cold_first_decision']]),short_hits=sum(x.get('short_hits',0) for x in facts),long_hits=sum(x.get('long_hits',0) for x in facts),mismatch_count=len(mismatches),mismatches=mismatches,details=facts,decisions_sha256=sha(out/'decisions.jsonl'))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if mismatches or n!=HISTORICAL_DECISIONS or report['valid_games']!=HISTORICAL_VALID:raise SystemExit(2)
    if args.require_speed and not all(report['cached'][k]<report['uncached'][k] for k in ('mean_ms','p50_ms','p95_ms','p99_ms')):raise SystemExit(3)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--maps',required=True);p.add_argument('--log',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);p.add_argument('--require-speed',action='store_true');run(p.parse_args())
