"""Strict structural evidence gate for one paired cache-only recipe.

Private historical and fresh tapes are linked to source, flags, actions and
recorded timings. Hash linkage is not an independent physics or timing audit.
"""
import collections,hashlib,json,math,statistics
from pathlib import Path
from katatank.duel_performance_binding import (PERFORMANCE_REPAIR,HISTORICAL_SHA,HISTORICAL_COMMIT,HISTORICAL_VALID,HISTORICAL_DECISIONS,performance_binding,tape_binding)
def digest(b):return hashlib.sha256(b).hexdigest()
def key(r):return r['map_sha256'],r['setup_sha256'],r['seed'],r['seat']
def expected_policy(r,model,mode):
    return (r.get('decision_cache')==mode and r['source'].get('dirty') is False and r.get('policy_binding')==performance_binding(model,r['source'],mode)
        and (r['outcome']=='invalid' or r.get('tape_policy_sha256')==tape_binding(r['policy_binding'],r['tape_file_sha256'],r['trace_sha256'])))
def distribution(vals):
    if not vals or any(type(v) not in (float,int) or not math.isfinite(v) or v<=0 for v in vals):raise ValueError('invalid timing samples')
    a=sorted(vals)
    def q(f):
        z=(len(a)-1)*f;i=int(z);return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(z-i)
    return dict(n=len(a),p50_ms=q(.5),p95_ms=q(.95),p99_ms=q(.99),max_ms=a[-1],mean_ms=statistics.fmean(a),over100=sum(v>100 for v in a))
def same_distribution(expected,actual):
    return set(expected)==set(actual) and all(type(actual[k]) in (float,int) and math.isclose(expected[k],actual[k],rel_tol=1e-9,abs_tol=1e-9) for k in expected)
def verify_history_and_replay(base,proof,history,replay,a,b,model):
    if proof['historical_baseline']['sha256']!=HISTORICAL_SHA:raise ValueError('original S5Q2 hash differs')
    hist={key(r):r for r in history}
    if len(history)!=16 or len(hist)!=16 or set(hist)!=set(a) or set(a)!=set(b):raise ValueError('historical/fresh preregistered pairing differs')
    if any(r['source'].get('commit')!=HISTORICAL_COMMIT or r['source'].get('dirty') is not False or r.get('model_sha256')!=model for r in history):raise ValueError('historical source/weights differ')
    invalid=[r for r in history if r['outcome']=='invalid']
    if len(invalid)!=16-HISTORICAL_VALID:raise ValueError('historical failure deleted')
    if replay.get('schema')!='katatank-cache-performance-v1' or replay.get('baseline_sha256')!=HISTORICAL_SHA or replay.get('checkpoint_sha256')!=model or replay.get('mismatch_count')!=0 or replay.get('mismatches')!=[] or replay.get('valid_games')!=HISTORICAL_VALID or replay.get('decisions')!=HISTORICAL_DECISIONS:raise ValueError('replay summary mismatch')
    if any(replay.get('source')!=r['source'] for r in list(a.values())+list(b.values())):raise ValueError('replay and fresh source mismatch')
    for k in ('compile_ms','model_load_ms'):
        if type(replay.get(k)) not in (float,int) or not math.isfinite(replay[k]) or replay[k]<0:raise ValueError('cold timing missing')
    folder=Path(str(base/proof['historical_baseline']['file'])+'.tapes');expected={}
    for k,r in hist.items():
        if r['outcome']=='invalid':continue
        g,_,__,seat=k;p=(folder/(g+'-'+str(seat)+'.json')).resolve()
        if base not in p.parents:raise ValueError('historical tape outside root')
        raw=p.read_bytes()
        if digest(raw)!=r['tape_file_sha256']:raise ValueError('historical tape hash')
        t=json.loads(raw)
        trace=b''.join(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n' for tick,acts in t)
        if digest(trace)!=r['trace_sha256'] or len(t)!=r['calls'][seat]:raise ValueError('historical trace linkage')
        for idx,(tick,acts) in enumerate(t):
            k=(g,seat,tick)
            if k in expected:raise ValueError('duplicate historical tick')
            expected[k]=(acts[seat],idx==0)
    path=((base/proof['replay']['file']).parent/'decisions.jsonl').resolve()
    if base not in path.parents:raise ValueError('replay trace outside root')
    raw=path.read_bytes()
    if digest(raw)!=replay['decisions_sha256']:raise ValueError('replay trace hash')
    seen=set();u=[];v=[];uc=[];vc=[];sh=lo=0
    for r in map(json.loads,raw.splitlines()):
        k=r['map'],r['seat'],r['tick']
        if k not in expected or k in seen:raise ValueError('replay decision coverage')
        act,cold=expected[k];seen.add(k)
        if r.get('identical') is not True or r.get('encoded_equal') is not True or r.get('prior_equal') is not True or any(r.get(n)!=act for n in ('recorded_action','uncached_action','cached_action')) or r.get('cold_first_decision') is not cold:raise ValueError('replay action identity mismatch')
        u.append(r['uncached_ms']);v.append(r['cached_ms'])
        if not cold:uc.append(r['uncached_ms']);vc.append(r['cached_ms'])
        if type(r['short_hits']) is not int or r['short_hits'] not in (0,1) or type(r['long_hits']) is not int or r['long_hits'] not in (0,1):raise ValueError('invalid cache reuse counts')
        sh+=r['short_hits'];lo+=r['long_hits']
    if seen!=set(expected) or len(seen)!=HISTORICAL_DECISIONS or sh!=replay['short_hits'] or lo!=replay['long_hits'] or sh<=0 or lo<=0:raise ValueError('replay count or actual cache-hit coverage')
    for name,vals in (('uncached',u),('cached',v),('uncached_without_first_per_game',uc),('cached_without_first_per_game',vc)):
        if not same_distribution(distribution(vals),replay[name]):raise ValueError('timing distribution not derived from trace')
    speed=all(replay['cached'][k]<replay['uncached'][k] for k in ('mean_ms','p50_ms','p95_ms','p99_ms'))
    return speed,[dict(map_sha256=r['map_sha256'],setup_sha256=r['setup_sha256'],seed=r['seed'],candidate_seat=r['seat'],invalid=r['invalid'],peak_ms=r['peak_ms'],tick=r.get('tick')) for r in invalid]
def verify_baseline_safety(s,a,source_sha):
    if s.get('source_eval_sha256')!=source_sha:raise ValueError('off-arm safety source mismatch')
    details=s['details'];by={(r['map'],r['seat']):r for r in details}
    if len(details)!=len(a) or set(by)!={(k[0],k[-1]) for k in a}:raise ValueError('off-arm safety pairing mismatch')
    valid=[]
    for k,r in a.items():
        x=by[k[0],k[-1]]
        if x['valid']!=(r['outcome']!='invalid') or x['valid'] and x['outcome']!=r['outcome']:raise ValueError('off-arm safety outcome mismatch')
        if x['valid']:valid.append(x)
    shots=sum(r['own_shots'] for r in valid);hits=sum(len(r['hit_opponent_events']) for r in valid);self_n=sum(len(r['self_hit_events']) for r in valid);death=sum(r['fatal_selfshot'] for r in valid)
    if (shots,hits,self_n,death,len(valid),dict(collections.Counter(r['outcome'] for r in valid)))!=(s['own_shots'],s['hits_on_opponent'],s['self_hits'],s['selfshot_deaths'],s['valid'],s['WDL']):raise ValueError('off-arm safety counts mismatch')
    return len(valid)==len(a) and not self_n and not death and all(not x.get('unknown_projectiles') for x in valid)
