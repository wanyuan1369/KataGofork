"""Consume a real open issue, run a bounded repair, always finalize its evidence.
This is private cloud work only; no website submission, external messaging or
automatic code generation/merge. All options are fixed to vetted local modules.
"""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from katatank.duel_feedback import atomic,claim,finalize,meta
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def execute(recipe,store):
    rp=Path(recipe).resolve();r=json.loads(rp.read_bytes());root=rp.parent
    if r['repair']!='timing-physics-v1' or r['issue']!='NO_FIRE':raise ValueError('unreviewed repair; implement and test explicitly')
    if not r['round_id'].replace('-','').isalnum() or not 1<=r['map_count']<=8:raise ValueError('limits')
    out=root/r['round_id']
    if out.exists():raise ValueError('round already has artifacts; archive failed round rather than overwrite')
    def f(name):
        p=(root/r[name]).resolve()
        if root!=p and root not in p.parents:raise ValueError('outside private experiment root')
        if not p.exists():raise ValueError('missing recipe input: '+name)
        return p
    base,baseline,train,trainmaps,devmaps,opp,ci=(f(k) for k in ('baseline_checkpoint','baseline_log','baseline_train','train_maps','dev_maps','opponent','ci'))
    scope=r['scope'];recipe_sha256=h(rp)
    controls=f('controls') if 'controls' in r else None
    # Validate input paths before claiming; exclusive round mkdir prevents two
    # identical recipes running concurrently. Different active leases reject.
    out.mkdir(exist_ok=False)
    v=claim(store,r['issue'],scope=scope,repair=r['repair'],round_id=r['round_id'],recipe_sha256=recipe_sha256)
    atomic(out/'claim.json',v)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',KATATANK_FIRE_PROFILE='instant-contact-2p-v1',KATATANK_REQUIRE_CLEAN='1')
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
    candidate=out/'model'/'candidate.ckpt';evaluation=out/'matches.jsonl'
    try:
        if run('training','duel_timing','--base',base,'--run',train,'--maps',trainmaps,'--out',out/'model')==0:
            if run('paired','duel_2p_pool','--maps',devmaps,'--opponent',opp,'--checkpoint',candidate,'--out',evaluation,'--start',r['map_start'],'--count',r['map_count'])==0:
                run('safety','duel_safety_gate','--log',evaluation,'--maps',devmaps,'--out',out/'safety.json','--require-guard')
                run('diagnosis','duel_fire_funnel','--maps',devmaps,'--eval',evaluation,'--checkpoint',candidate,'--train',train,'--out',out/'funnel')
    finally:
        candidates={'baseline':baseline,'candidate':evaluation,'safety':out/'safety.json','funnel':out/'funnel'/'report.json','ci':ci,'training':out/'model'/'report.json'}
        if controls:candidates['controls']=controls
        m=dict(schema='katatank-batch-manifest-v2',round_id=r['round_id'],parent=v['parent'],claim_id=v['claim_id'],scope=scope,issue=r['issue'],repair=r['repair'],recipe_sha256=recipe_sha256,expected_games=2*r['map_count'],baseline_sha=h(base) if base.exists() else None,candidate_sha=h(candidate) if candidate.exists() else None,files={k:{'file':str(p.relative_to(root)),'sha256':h(p) if p.is_file() else None} for k,p in candidates.items()})
        mp=root/(r['round_id']+'-manifest.json');atomic(mp,m);receipt=finalize(store,mp);atomic(out/'next.json',receipt)
    return receipt
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recipe',required=True);p.add_argument('--store',required=True);a=p.parse_args();res=execute(a.recipe,a.store);print(json.dumps(dict(round=res['round_id'],complete=res['complete'],next=res['next'])))
    if not res['complete']:raise SystemExit(2)
