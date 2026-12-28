"""Local durable 2P evidence -> issues -> bounded repair -> next batch.
No inferred wins; no automatic public push/merge/submission. Atomic JSON under
an exclusive lock. A failed or absent required artifact creates a blocking issue.
"""
import argparse,collections,contextlib,datetime,fcntl,hashlib,json,os,re,subprocess,sys,tempfile
from pathlib import Path
from katatank.baby7_worker import FILE_SHA,ELF_SHA
def digest(b):return hashlib.sha256(b).hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.queue-',suffix='.tmp')
    try:
        with os.fdopen(fd,'w') as f:json.dump(data,f,indent=2,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
        fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
@contextlib.contextmanager
def locked(store):
    store=Path(store);store.mkdir(parents=True,exist_ok=True)
    with (store/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);yield store
def empty():return dict(schema='katatank-open-queue-v1',revision=0,last_round=None,issues={},claims=[])
def meta(s):return json.loads((s/'queue.json').read_bytes()) if (s/'queue.json').exists() else empty()
SPECS={
 'EVIDENCE':(0,'duel_feedback','Supply every required artifact, hash and provenance; re-run checker on a fresh round.',('manifest',)),
 'PERFORMANCE':(1,'duel_2p_pool','Both arms have exactly the predeclared map/seat keys, correct native hashes, no fallback/errors, no step over 100 ms.',('candidate','baseline')),
 'SELF_HIT':(1,'duel_safe_fire/duel_flight_oracle','No source-owned projectile damage or lethal self-shot in valid frozen paired games including at least two opponent hits; synthetic controls also required.',('safety','candidate')),
 'NO_FIRE':(2,'duel_fire_funnel/duel_timing','At least two distinct maps with actual emitted shots and enemy hits under the public-only guard; terminal replays show zero self damage.',('safety','funnel')),
 'NO_WINDOW':(2,'duel_public_guide/duel_forward_cert','At least two maps reach a public certified opportunity, with real hits, using only legal observations; do not relax disputed physics.',('safety','funnel')),
 'NATIVE_WINS':(3,'duel_curriculum/duel_public_guide','At least two different predeclared maps produce outright wins across both seats collectively; valid, no self damage and at least two maps with hits. Then test wider heldout maps, not release.',('candidate','safety','training')),
 'UPSTREAM':(4,'audit-control/katatank.audit','Matching reviewed/live three-way baseline and confirmed semantic controller checks for this exact tree. Red/skipped/incomplete is not pass.',('ci',)),
}
def issue(k,state,why,proof,scope):
    pri,module,gate,refs=SPECS[k]
    return dict(id=k,scope=scope,priority=pri,state=state,diagnosis=why,module=module,acceptance=gate,evidence={n:proof.get(n) for n in refs})
def rows(x):return [json.loads(v) for v in x.splitlines() if v]
def match_key(r):return r['map_sha256'],r['setup_sha256'],r['seed'],r['seat']
def check_rows(r,model):
    d={};invalid=0
    for z in r:
        k=match_key(z)
        if k in d or k[-1] not in (0,1) or z['model_sha256']!=model:raise ValueError('duplicate seat or changed model')
        if z['outcome']=='invalid':invalid+=1
        elif z['outcome'] not in ('win','loss','draw') or z.get('invalid') is not None:raise ValueError('bad match classification')
        else:
            op=z['opponent']
            if op.get('file')!=FILE_SHA or op.get('library')!=ELF_SHA or op.get('native') is not True or op.get('clock') is not True or z.get('native_fallback_frames')!=0 or len(z['peak_ms'])!=2 or not all(0<t<=100 for t in z['peak_ms']):invalid+=1
            if not re.fullmatch('[0-9a-f]{64}',z['terminal_state_sha256']):raise ValueError('missing terminal hash')
            if z['scores'][k[-1]]!={'win':100,'loss':0,'draw':50}[z['outcome']]:raise ValueError('score mismatch')
        d[k]=z
    if any((g,setup,seed,1-s) not in d for g,setup,seed,s in d):raise ValueError('missing reverse seats')
    return d,invalid
def derive(manifest,base):
    req=('baseline','candidate','safety','funnel','ci','training')
    proof={};obj={};err=[]
    for k in req:
        try:
            rec=manifest['files'][k];p=(base/rec['file']).resolve()
            if p!=base and base not in p.parents:raise ValueError('outside evidence root')
            b=p.read_bytes()
            if digest(b)!=rec['sha256']:raise ValueError('hash mismatch')
            proof[k]=dict(file=rec['file'],sha256=digest(b))
            obj[k]=rows(b) if k in ('baseline','candidate') else json.loads(b)
        except (OSError,KeyError,ValueError) as failure:err.append(k+': '+str(failure))
    scope=manifest.get('scope','2p-development')
    if err:return {'EVIDENCE':issue('EVIDENCE','open','; '.join(err),proof,scope)},proof,False
    try:
        a,aa=check_rows(obj['baseline'],manifest['baseline_sha']);b,bb=check_rows(obj['candidate'],manifest['candidate_sha'])
        if len(a)!=manifest['expected_games'] or set(a)!=set(b) or len(b)<2:raise ValueError('unpaired/predeclared count')
        summ=obj['safety'];f=obj['funnel'];train=obj['training'];ci=obj['ci']
        if train.get('candidate_sha256',train.get('checkpoint_sha256'))!=manifest['candidate_sha']:raise ValueError('training checkpoint mismatch')
        if f.get('model_sha256')!=manifest['candidate_sha'] or f.get('source_eval_sha256')!=proof['candidate']['sha256'] or not f.get('active_decisions') or sum(f['attribution'].values())!=f['active_decisions']:raise ValueError('per-decision attribution missing, stale, or not exhaustive')
        details=summ['details']
        if len(details)!=len(b) or {(r['map'],r['seat']) for r in details}!={(k[0],k[-1]) for k in b}:raise ValueError('safety coverage mismatch')
        rr={(x['map'],x['seat']):x for x in details};valid=sum(x['valid'] for x in details);w=collections.Counter()
        for (g,_,__,seat),z in b.items():
            s=rr[g,seat]
            if s['valid']!=(z['outcome']!='invalid') or s['valid'] and s['outcome']!=z['outcome']:raise ValueError('safety/result mismatch')
            if s['valid']:w[z['outcome']]+=1
        if dict(w)!=summ['WDL'] or valid!=summ['valid']:raise ValueError('WDL sum mismatch')
        self_n=sum(len(z['self_hit_events']) for z in details if z['valid']);death=sum(z['fatal_selfshot'] for z in details if z['valid']);shots=sum(z['own_shots'] for z in details if z['valid']);hits=sum(len(z['hit_opponent_events']) for z in details if z['valid'])
        if (self_n,death,shots,hits)!=(summ['self_hits'],summ['selfshot_deaths'],summ['own_shots'],summ['hits_on_opponent']):raise ValueError('safety counters differ from confirmed games')
        if not ci.get('tree') or not ci.get('run') or not ci.get('jobs'):raise ValueError('missing independent CI health')
        if set(z['source']['tree'] for z in b.values())!={ci['tree']}:raise ValueError('CI tree differs from evaluated tree')
        timed=aa+bb;strict=len(b)>=16 and not timed and all(z['valid'] and not z.get('unknown_projectiles') for z in details)
        hitmaps={z['map'] for z in details if z['valid'] and z['own_shots'] and z['hit_opponent_events']};windows={z['map'] for z in details if z['valid'] and z['contact_certificate_frames']};wins=[k for k,z in b.items() if z['outcome']=='win']
        clean=strict and self_n==0 and death==0;off=clean and len(hitmaps)>=2
        states={'EVIDENCE':(True,'Required artifact digests, model, pair and scope matched.'),'PERFORMANCE':(strict,f'{timed} invalid/fallback/timeout across both arms.'),'SELF_HIT':(off,f'{self_n} own hits; {death} selfshot deaths; {len(hitmaps)} maps with enemy hits.'),'NO_FIRE':(off,f'{shots} actual shots, {hits} hits, {len(hitmaps)} distinct maps with verified hits.'),'NO_WINDOW':(off and len(windows)>=2,f'{len(windows)} maps with a certified opportunity; causes: '+json.dumps(f['attribution'],sort_keys=True)),'NATIVE_WINS':(off and len({k[0] for k in wins})>=2 and len({k[-1] for k in wins})==2,f'{dict(w)}; need wins on >=2 different maps across both seats.'),'UPSTREAM':(ci['live_three_way_pass'] is True and ci['independent_semantics_executed'] is True and all(v=='success' for v in ci['jobs'].values()),'Live refs and scope-specific independent verifier must both pass.')}
        return {k:issue(k,'verified' if passed else 'open',why,proof,scope) for k,(passed,why) in states.items()},proof,True
    except (ValueError,KeyError,TypeError,IndexError) as ex:return {'EVIDENCE':issue('EVIDENCE','open',str(ex),proof,scope)},proof,False
def finalize(store,manifest):
    mp=Path(manifest).resolve();m=json.loads(mp.read_bytes());base=mp.parent
    rid=m.get('round_id','')
    if not re.fullmatch('[a-zA-Z0-9_-]{1,80}',rid):raise ValueError('bad round ID')
    with locked(store) as s:
        q=meta(s);key=digest(mp.read_bytes());f=s/('receipt-'+rid+'.json')
        pending=s/('pending-'+rid+'.json')
        if not f.exists() and pending.exists() and q['last_round']==rid:
            pending_doc=json.loads(pending.read_bytes())
            if pending_doc['manifest_sha256']!=key or pending_doc['revision']!=q['revision']:raise ValueError('write-ahead record mismatch')
            os.replace(pending,f)
        if f.exists():
            r=json.loads(f.read_bytes())
            if r['manifest_sha256']!=key:raise ValueError('immutable round reused')
            if q['last_round']!=rid and q['revision']<r['revision']:raise ValueError('incomplete queue transaction, reconcile receipt');return r
            return r
        if m.get('parent')!=q['last_round']:raise ValueError('stale parent')
        if q['last_round'] and not any(v['parent']==q['last_round'] and v.get('claim_id')==m.get('claim_id') for v in q['claims']):raise ValueError('round has not consumed a live issue claim')
        issues,proof,complete=derive(m,base)
        for k,z in issues.items():
            old=q['issues'].get(k,{})
            z.update(first_seen=old.get('first_seen',rid),last_checked=rid)
            if old.get('state')=='open' and z['state']=='verified':z['closed_by']=rid
            q['issues'][k]=z
        q['revision']+=1;q['last_round']=rid;q['updated_utc']=stamp()
        result=dict(round_id=rid,revision=q['revision'],manifest_sha256=key,complete=complete,issues=q['issues'],evidence=proof,closed=[k for k,v in issues.items() if v.get('closed_by')==rid],next=[k for k,v in sorted(q['issues'].items(),key=lambda kv:(kv[1]['priority'],kv[0])) if v['state']=='open'])
        # Pending write-ahead receipt before the queue pointer, then finish its
        # immutable publication. Restart can recover if the last rename failed.
        t=s/('pending-'+rid+'.json');atomic(t,result);atomic(s/'queue.json',q);os.replace(t,f);return result
def claim(store,issue_id=None):
    with locked(store) as s:
        q=meta(s)
        if not q['last_round']:raise ValueError('finalize a real round before starting')
        pred=s/('receipt-'+q['last_round']+'.json');pending=s/('pending-'+q['last_round']+'.json')
        if not pred.exists() and pending.exists():os.replace(pending,pred)
        rec=json.loads(pred.read_bytes())
        if rec['revision']!=q['revision']:raise ValueError('stale/corrupt receipt')
        if not rec['next']:raise ValueError('nothing open')
        pick=issue_id or rec['next'][0]
        if pick not in rec['next']:raise ValueError('not an open issue')
        v=dict(issue=pick,parent=q['last_round'],revision=q['revision'],claimed_utc=stamp(),module=q['issues'][pick]['module'],acceptance=q['issues'][pick]['acceptance'])
        v['claim_id']=digest(json.dumps(v,sort_keys=True).encode());q['claims'].append(v);atomic(s/'queue.json',q);return v
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('finalize','claim','status'));p.add_argument('--store',required=True);p.add_argument('--manifest');p.add_argument('--issue');a=p.parse_args()
    r=finalize(a.store,a.manifest) if a.action=='finalize' else claim(a.store,a.issue) if a.action=='claim' else meta(Path(a.store))
    print(json.dumps(r,ensure_ascii=False,indent=2))
    if a.action=='finalize' and not r['complete']:raise SystemExit(2)
if __name__=='__main__':main()
