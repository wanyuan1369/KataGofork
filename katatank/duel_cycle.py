"""Consume a real open issue, run a bounded repair, always finalize its evidence.
This is private cloud work only; no website submission, external messaging or
automatic code generation/merge. All options are fixed to vetted local modules.
"""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from katatank.duel_feedback import atomic,claim,finalize,meta
from katatank.duel_hybrid_binding import REPAIR,binding
from katatank.duel_performance_binding import PERFORMANCE_REPAIR,HISTORICAL_SHA
from katatank.duel_learning_binding import LEARNING_REPAIR,WEIGHTS,ARCHIVE_SHA
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def execute(recipe,store,*,expected_recipe_sha=None,expected_basis=None):
    rp=Path(recipe).resolve();raw=rp.read_bytes();r=json.loads(raw);root=rp.parent
    if expected_recipe_sha is not None and hashlib.sha256(raw).hexdigest()!=expected_recipe_sha:raise ValueError('recipe changed before execution')
    if expected_basis is not None and r.get('expected_basis')!=expected_basis:raise ValueError('unregistered execution basis')
    hybrid=r['repair']==REPAIR and r['issue']=='NO_WINDOW'
    performance=r['repair']==PERFORMANCE_REPAIR and r['issue']=='PERFORMANCE'
    learning=r['repair']==LEARNING_REPAIR and r['issue']=='NN_ONLY_FIRE'
    archived=learning and r.get('archive_ingest') is True
    inference=hybrid or performance or learning
    if not inference and (r['repair']!='timing-physics-v1' or r['issue']!='NO_FIRE'):raise ValueError('unreviewed repair; implement and test explicitly')
    if not r['round_id'].replace('-','').isalnum() or not 1<=r['map_count']<=8:raise ValueError('limits')
    out=root/r['round_id']
    if out.exists():raise ValueError('round already has artifacts; archive failed round rather than overwrite')
    def f(name):
        p=(root/r[name]).resolve()
        if root!=p and root not in p.parents:raise ValueError('outside private experiment root')
        if not p.exists():raise ValueError('missing recipe input: '+name)
        return p
    base,devmaps,opp,ci=(f(k) for k in ('baseline_checkpoint','dev_maps','opponent','ci'))
    baseline=f('baseline_log') if not learning else None
    if learning:
        if archived:
            archive_base,archive_own=f('baseline_log'),f('candidate_log')
            if h(archive_base)!=ARCHIVE_SHA['root-only'] or h(archive_own)!=ARCHIVE_SHA['root-plus-own']:raise ValueError('immutable archives differ')
        own,root_report,own_report,courses,search,aux,trainmaps=(f(k) for k in ('candidate_checkpoint','baseline_train_report','candidate_train_report','courses','search_root','aux','train_maps'))
        if h(base)!=WEIGHTS['root-only'] or h(own)!=WEIGHTS['root-plus-own'] or r['map_start']!=0 or r['map_count']!=8:raise ValueError('learning requires reviewed frozen pair and original eight starts')
    elif inference:
        if r['map_count']!=8:raise ValueError('hybrid requires eight paired maps')
        if performance and (r['map_start']!=0 or h(baseline)!=HISTORICAL_SHA):raise ValueError('performance requires preserved exact S5Q2 and predeclared eight-map start')
        weight_origin=f('weight_origin')
        origin=json.loads(weight_origin.read_bytes())
        if origin.get('candidate_sha256',origin.get('checkpoint_sha256'))!=h(base):raise ValueError('weight origin mismatch')
    else:
        train,trainmaps=(f(k) for k in ('baseline_train','train_maps'));tapes=f('tape_store') if 'tape_store' in r else None
    scope=r['scope'];recipe_sha256=hashlib.sha256(raw).hexdigest()
    controls=f('controls') if 'controls' in r else None
    # Validate input paths before claiming; exclusive round mkdir prevents two
    # identical recipes running concurrently. Different active leases reject.
    out.mkdir(exist_ok=False)
    try:v=claim(store,r['issue'],scope=scope,repair=r['repair'],round_id=r['round_id'],recipe_sha256=recipe_sha256,expected_basis=r.get('expected_basis'))
    except BaseException:
        out.rmdir();raise
    atomic(out/'claim.json',v)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',KATATANK_FIRE_PROFILE='locked-flight-2p-v3' if inference else 'instant-contact-2p-v1',KATATANK_REQUIRE_CLEAN='1')
    env['KATATANK_FEATURE_PROFILE']='subcell-v2' if learning else 'v1'
    events=[]
    def run(tag,mod,*args):
        cmd=[sys.executable,'-m','katatank.'+mod,*map(str,args)]
        with (out/(tag+'.log')).open('xb') as log:
            try:
                res=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=1200,check=False)
                code=res.returncode;reason='exit'
            except subprocess.TimeoutExpired:
                code=124;reason='timeout';log.write(b'\n1200 second stage timeout\n')
            except OSError as exc:
                code=125;reason='launch_failure';log.write((str(exc)+'\n').encode())
        events.append(dict(stage=tag,exit=code,reason=reason,log_sha256=h(out/(tag+'.log'))));atomic(out/'steps.json',events);return code
    candidate=own if learning else base if inference else out/'model'/'candidate.ckpt';evaluation=out/'matches.jsonl'
    historical=baseline if performance else None
    if performance or learning:baseline=out/('baseline-archive-derived.jsonl' if archived else 'baseline-fresh.jsonl')
    if archived:evaluation=out/'candidate-archive-derived.jsonl'
    trainreport=out/'learning-preflight.json' if learning else out/'frozen-weight-origin.json' if inference else out/'model'/'report.json'
    try:
        if learning:
            if run('learning_preflight','duel_learning_preflight','--root-report',root_report,'--own-report',own_report,'--root-ck',base,'--own-ck',candidate,'--courses',courses,'--search',search,'--aux',aux,'--dev',devmaps,'--train-maps',trainmaps,'--evidence-root',root,'--out',trainreport)==0:
                for tag,ck,log,mode in [('baseline',base,baseline,'root-only'),('candidate',candidate,evaluation,'root-plus-own')]:
                    if archived:run(tag,'duel_learning_archive','--original',archive_base if mode=='root-only' else archive_own,'--out',log,'--mode',mode)
                    else:run(tag,'duel_2p_pool','--maps',devmaps,'--opponent',opp,'--checkpoint',ck,'--out',log,'--start',0,'--count',8,'--threads',1,'--fixed-scout','--learning-arm',mode)
                run('baseline_safety','duel_safety_gate','--log',baseline,'--maps',devmaps,'--out',out/'baseline-safety.json','--require-guard')
                run('safety','duel_safety_gate','--log',evaluation,'--maps',devmaps,'--out',out/'safety.json','--require-guard')
                run('baseline_diagnosis','duel_learning_funnel','--maps',devmaps,'--eval',baseline,'--checkpoint',base,'--out',out/'baseline-funnel','--mode','root-only',*(['--archive-mode'] if archived else []))
                run('diagnosis','duel_learning_funnel','--maps',devmaps,'--eval',evaluation,'--checkpoint',candidate,'--out',out/'funnel','--mode','root-plus-own',*(['--archive-mode'] if archived else []))
        elif performance:
            atomic(trainreport,dict(schema='katatank-inference-only-v1',candidate_sha256=h(base),weight_origin_file=str(weight_origin.relative_to(root)),weight_origin_sha256=h(weight_origin),optimizer_steps=0,repair=PERFORMANCE_REPAIR))
            if run('replay','duel_cache_replay','--maps',devmaps,'--log',historical,'--checkpoint',base,'--out',out/'replay','--require-speed')==0:
                # Fresh paired arms are independent complete games against the
                # original executable opponent. Neither may replace S5Q2.
                run('baseline','duel_public_guide','--maps',devmaps,'--opponent',opp,'--checkpoint',base,'--out',baseline,'--start',0,'--count',8,'--style','sniper','--decision-cache','off')
                run('candidate','duel_public_guide','--maps',devmaps,'--opponent',opp,'--checkpoint',base,'--out',evaluation,'--start',0,'--count',8,'--style','sniper','--decision-cache','on')
                run('baseline_safety','duel_safety_gate','--log',baseline,'--maps',devmaps,'--out',out/'baseline-safety.json','--require-guard')
                run('safety','duel_safety_gate','--log',evaluation,'--maps',devmaps,'--out',out/'safety.json','--require-guard')
                run('baseline_diagnosis','duel_hybrid_funnel','--maps',devmaps,'--eval',baseline,'--checkpoint',base,'--out',out/'baseline-funnel','--decision-cache','off')
                run('diagnosis','duel_hybrid_funnel','--maps',devmaps,'--eval',evaluation,'--checkpoint',base,'--out',out/'funnel','--decision-cache','on')
        elif hybrid:
            atomic(trainreport,dict(schema='katatank-inference-only-v1',candidate_sha256=h(base),weight_origin_file=str(weight_origin.relative_to(root)),weight_origin_sha256=h(weight_origin),optimizer_steps=0,repair=REPAIR))
            if run('paired','duel_public_guide','--maps',devmaps,'--opponent',opp,'--checkpoint',candidate,'--out',evaluation,'--start',r['map_start'],'--count',r['map_count'],'--style','sniper')==0:
                run('safety','duel_safety_gate','--log',evaluation,'--maps',devmaps,'--out',out/'safety.json','--require-guard')
                run('diagnosis','duel_hybrid_funnel','--maps',devmaps,'--eval',evaluation,'--checkpoint',candidate,'--out',out/'funnel')
        elif run('training','duel_timing','--base',base,'--run',train,'--maps',trainmaps,'--out',out/'model',*(['--tape-store',tapes] if tapes else []))==0:
            if run('paired','duel_2p_pool','--maps',devmaps,'--opponent',opp,'--checkpoint',candidate,'--out',evaluation,'--start',r['map_start'],'--count',r['map_count'])==0:
                run('safety','duel_safety_gate','--log',evaluation,'--maps',devmaps,'--out',out/'safety.json','--require-guard')
                run('diagnosis','duel_fire_funnel','--maps',devmaps,'--eval',evaluation,'--checkpoint',candidate,'--train',train,'--out',out/'funnel')
    finally:
        candidates={'stages':out/'steps.json','baseline':baseline,'candidate':evaluation,'safety':out/'safety.json','funnel':out/'funnel'/'report.json','ci':ci,'training':trainreport}
        if controls:candidates['controls']=controls
        if inference and not learning:candidates['weight_origin']=weight_origin
        if learning:candidates.update(baseline_safety=out/'baseline-safety.json',baseline_funnel=out/'baseline-funnel'/'report.json',baseline_train_report=root_report,candidate_train_report=own_report)
        if archived:candidates.update(archive_original_baseline=archive_base,archive_original_candidate=archive_own)
        if performance:candidates.update(historical_baseline=historical,replay=out/'replay'/'report.json',baseline_safety=out/'baseline-safety.json',baseline_funnel=out/'baseline-funnel'/'report.json')
        m=dict(schema='katatank-batch-manifest-v2',round_id=r['round_id'],parent=v['parent'],claim_id=v['claim_id'],scope=scope,issue=r['issue'],repair=r['repair'],recipe_sha256=recipe_sha256,expected_games=2*r['map_count'],baseline_sha=h(base) if base.exists() else None,candidate_sha=h(candidate) if candidate.exists() else None,files={k:{'file':str(p.relative_to(root)),'sha256':h(p) if p.is_file() else None} for k,p in candidates.items()})
        if learning:m.update(archive_ingest=archived,new_games=(0 if archived else 2*r['map_count']))
        mp=root/(r['round_id']+'-manifest.json');atomic(mp,m);receipt=finalize(store,mp);atomic(out/'next.json',receipt)
    return receipt
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recipe',required=True);p.add_argument('--store',required=True);a=p.parse_args();res=execute(a.recipe,a.store);print(json.dumps(dict(round=res['round_id'],complete=res['complete'],next=res['next'])))
    if not res['complete']:raise SystemExit(2)
