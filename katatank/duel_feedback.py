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
 'PERFORMANCE':(1,'duel_2p_pool','Both fresh arms have exactly the predeclared map/seat keys, correct native hashes, no fallback/errors, no step over 100 ms. Cache repair also requires exact complete historical action replay and measured timing benefit without erasing older failure.',('candidate','baseline','historical_baseline','replay','baseline_safety','baseline_funnel')),
 'SELF_HIT':(1,'duel_safe_fire/duel_flight_oracle','No source-owned projectile damage or lethal self-shot in valid frozen paired games including at least two opponent hits; synthetic controls also required.',('safety','candidate','controls')),
 'NN_ONLY_FIRE':(2,'duel_timing/duel_curriculum','Same reviewed self-trained neural deployment, without a scripted movement wrapper, must deliver verified enemy hits on two distinct real maps and no self damage. A frozen-weight hybrid cannot close this issue.',('candidate','funnel','training')),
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
# These are *normalized* required names, not arbitrary labels from a caller.
# External controller/API adapter must resolve real GitHub job names/IDs.
CI_REQUIRED=frozenset(('evidence-contract','compare','separate-controller/independent',
    'separate-controller/semantic-probes','separate-controller/optimizer-probes',
    'required-verdict'))
CONTROL_REQUIRED=frozenset(('wall-reflection-positive','clear-lane-negative','self-reflection-rejected'))
from katatank.duel_hybrid_binding import REPAIR,PARAMS,binding
from katatank.duel_performance_binding import PERFORMANCE_REPAIR,performance_binding
from katatank.duel_performance_verify import expected_policy,verify_history_and_replay,verify_baseline_safety
from katatank.duel_learning_binding import LEARNING_REPAIR,MODES as LEARN_MODES,WEIGHTS as LEARN_WEIGHTS,FEATURE as LEARN_FEATURE,FIRE as LEARN_FIRE,binding as learn_binding,tape_binding as learn_tape_binding,ARCHIVE_SHA as LEARN_ARCHIVE_SHA,archive_row as learn_archive_row
from katatank.duel_learning_preflight import REPORTS as LEARN_REPORTS,verify_reports as verify_learning_reports,INIT as LEARN_INIT,DEV as LEARN_DEV
REPAIR_ISSUES={'timing-physics-v1':'NO_FIRE','evidence-recheck-v1':'EVIDENCE',REPAIR:'NO_WINDOW',PERFORMANCE_REPAIR:'PERFORMANCE',LEARNING_REPAIR:'NN_ONLY_FIRE'}
def verify_ci(ci,b):
    commits={z['source'].get('commit') for z in b.values()}
    trees={z['source'].get('tree') for z in b.values()}
    jobs=ci.get('jobs',{})
    if ci.get('conclusion')=='startup_failure':
        return False, 'GitHub startup failure; account email verification required if the run page reports it; verify exact run before retrying. '+str(ci.get('startup_reason','No executed jobs.'))
    stage=ci.get('controller_staging',{})
    stage_ok=(stage.get('valid') is True and stage.get('run')==51934882000 and stage.get('job')==160572084587 and stage.get('commit')=='27fd3badfe90f3f8547c5b0dbf6e188c4461839b' and stage.get('scope')=='controller-staging-only')
    auxiliary='separate-controller/controller-staging'
    ok=(stage_ok and len(commits)==1 and ci.get('commit') in commits and re.fullmatch(r'[0-9a-f]{40}',str(ci.get('commit'))) is not None
        and len(trees)==1 and ci.get('tree') in trees and ci.get('conclusion')=='success'
        and set(jobs)>=CI_REQUIRED and ci.get('executed_jobs')==len([k for k in jobs if k!=auxiliary or jobs[k]!='skipped'])
        and all(v=='success' or (k==auxiliary and v=='skipped') for k,v in jobs.items())
        and ci.get('live_three_way_pass') is True and ci.get('independent_semantics_executed') is True)
    return ok,'Exact candidate SHA/tree, required named jobs and independent semantic checks must all pass.'
def verify_controls(c,b,base):
    # This file is an independently captured control log, not a candidate's
    # claimed success bit; local hashes alone do not authenticate its issuer.
    try:
        source=(base/c['evidence_file']).resolve()
        if base not in source.parents or digest(source.read_bytes())!=c['evidence_sha256']:return False
    except (OSError,ValueError,KeyError,TypeError):return False
    return (c.get('independent') is True and c.get('commit') in {z['source'].get('commit') for z in b.values()}
        and c.get('tree') in {z['source'].get('tree') for z in b.values()}
        and c.get('authority') not in (None,'','candidate','self')
        and c.get('evidence_sha256') not in (None,'')
        and set(c.get('controls',{}))>=CONTROL_REQUIRED
        and all(z=='success' for z in c.get('controls',{}).values()))
def verified_tapes(manifest,base,proof,a,b,f):
    # Structural linkage only. Physics correctness still depends on referee replay
    # and external audit. Never treat a digest as a third-party signature.
    expected={}
    for arm,rows_ in [('baseline',a),('candidate',b)]:
        folder=Path(str(base/proof[arm]['file'])+'.tapes')
        for k,z in rows_.items():
            if z['outcome']=='invalid':continue
            g,_,__,seat=k
            if not re.fullmatch(r'[0-9a-f]{64}',g):raise ValueError('invalid map hash')
            if z.get('source',{}).get('dirty') is not False:raise ValueError('dirty or unbound source')
            p=(folder/(g+'-'+str(seat)+'.json')).resolve()
            if base not in p.parents:raise ValueError('tape outside evidence root')
            raw=p.read_bytes()
            if digest(raw)!=z.get('tape_file_sha256'):raise ValueError('tape hash mismatch')
            tape=json.loads(raw)
            trace=b''.join(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n' for tick,acts in tape)
            if digest(trace)!=z.get('trace_sha256'):raise ValueError('action trace hash mismatch')
            if len(tape)!=z['calls'][seat]:raise ValueError('decision count mismatch')
            if arm=='candidate':
                for tick,acts in tape:
                    key=g,seat,tick
                    if key in expected:raise ValueError('duplicate tape tick')
                    expected[key]=acts[seat]
    p=(base/proof['funnel']['file']).parent/'decisions.jsonl'
    p=p.resolve()
    if base not in p.parents:raise ValueError('decision trace outside evidence root')
    raw=p.read_bytes()
    if digest(raw)!=f.get('decisions_sha256'):raise ValueError('decision trace hash mismatch')
    hist=collections.Counter();seen=set();hybrid_windows=set();hybrid_emitted=0
    for z in rows(raw):
        k=z['map'],z['seat'],z['tick']
        if k in seen or k not in expected or z['requested']!=bool(expected[k].get('fire')):raise ValueError('decision trace not linked to tape')
        seen.add(k)
        if manifest.get('repair') in (REPAIR,PERFORMANCE_REPAIR,LEARNING_REPAIR):
            if manifest.get('repair')==PERFORMANCE_REPAIR and z.get('decision_cache')!=manifest.get('_cache_arm'):raise ValueError('decision cache arm differs')
            if manifest.get('repair')==LEARNING_REPAIR and z.get('learning_arm')!=manifest.get('_learning_arm'):raise ValueError('learning arm mismatch')
            if z.get('action')!=expected[k] or z.get('reconstructed_action')!=expected[k] or z.get('policy_sha256')!=f['policy_binding']['policy_sha256']:raise ValueError('hybrid reconstructed action/binding mismatch')
            if z['requested'] and (not z.get('certified_window') or z.get('selected_certificate') not in (('public-legal-mask',) if manifest.get('repair')==LEARNING_REPAIR else ('forward-contact','full-flight'))):raise ValueError('hybrid uncertified request')
            if z.get('certified_window'):hybrid_windows.add(z['map'])
            hybrid_emitted+=z['emitted']
        if z['reason']!='preparation':hist[z['reason']]+=1
    if seen!=set(expected) or dict(hist)!=f['attribution']:raise ValueError('decision trace coverage/attribution mismatch')
    if manifest.get('repair') in (REPAIR,PERFORMANCE_REPAIR,LEARNING_REPAIR) and hybrid_emitted!=f.get('metrics',{}).get('actual_emitted',0):raise ValueError('hybrid emission trace total mismatch')
    return hybrid_windows
def check_stages(stagepath,stages,repair):
    expected=(['learning_preflight','baseline','candidate','baseline_safety','safety','baseline_diagnosis','diagnosis'] if repair==LEARNING_REPAIR else ['replay','baseline','candidate','baseline_safety','safety','baseline_diagnosis','diagnosis'] if repair==PERFORMANCE_REPAIR else ['paired','safety','diagnosis'] if repair==REPAIR else ['training','paired','safety','diagnosis'])
    if [x['stage'] for x in stages]!=expected:raise ValueError('required stage missing, duplicated or out of sequence')
    failed=[]
    for row in stages:
        log=stagepath.parent/(row['stage']+'.log')
        if log.is_symlink() or not log.is_file() or digest(log.read_bytes())!=row['log_sha256']:raise ValueError('bound stage log not verified: '+row['stage'])
        if type(row['exit']) is not int or row['reason'] not in ('exit','timeout','launch_failure'):raise ValueError('invalid stage termination record')
        if row['exit']!=0 or row['reason']!='exit':failed.append(dict(stage=row['stage'],exit=row['exit'],reason=row['reason'],log_sha256=row['log_sha256']))
    return failed
def derive(manifest,base):
    req=('baseline','candidate','safety','funnel','ci','training')+ (('controls',) if 'controls' in manifest.get('files',{}) else ())
    repair=manifest.get('repair');performance=repair==PERFORMANCE_REPAIR;learning=repair==LEARNING_REPAIR;archived=learning and manifest.get('archive_ingest') is True;is_hybrid=repair in (REPAIR,PERFORMANCE_REPAIR)
    if repair in ('timing-physics-v1',REPAIR,PERFORMANCE_REPAIR,LEARNING_REPAIR):req+=('stages',)
    if is_hybrid:req+=('weight_origin',)
    if performance:req+=('historical_baseline','replay','baseline_safety','baseline_funnel')
    if learning:req+=('baseline_safety','baseline_funnel','baseline_train_report','candidate_train_report')
    if archived:req+=('archive_original_baseline','archive_original_candidate')
    proof={};obj={};err=[]
    for k in req:
        try:
            rec=manifest['files'][k];p=(base/rec['file']).resolve()
            if p!=base and base not in p.parents:raise ValueError('outside evidence root')
            b=p.read_bytes()
            if digest(b)!=rec['sha256']:raise ValueError('hash mismatch')
            proof[k]=dict(file=rec['file'],sha256=digest(b))
            obj[k]=rows(b) if k in ('baseline','candidate','historical_baseline','archive_original_baseline','archive_original_candidate') else json.loads(b)
        except (OSError,KeyError,ValueError) as failure:err.append(k+': '+str(failure))
    scope=manifest.get('scope','2p-development')
    if err:return {'EVIDENCE':dict(issue('EVIDENCE','open','; '.join(err),proof,scope),integrity='unverified',execution='unknown')},proof,False
    try:
        failed_stages=check_stages((base/proof['stages']['file']).resolve(),obj['stages'],manifest['repair']) if 'stages' in obj else []
        a,aa=check_rows(obj['baseline'],manifest['baseline_sha']);b,bb=check_rows(obj['candidate'],manifest['candidate_sha'])
        from katatank.duel_development_roster import require as require_roster
        roster=require_roster(manifest['scope'],b.keys())
        if len(a)!=manifest['expected_games'] or set(a)!=set(b) or len(b)<2:raise ValueError('unpaired/predeclared count')
        summ=obj['safety'];f=obj['funnel'];train=obj['training'];ci=obj['ci']
        if train.get('candidate_sha256',train.get('checkpoint_sha256'))!=manifest['candidate_sha']:raise ValueError('training checkpoint mismatch')
        if f.get('model_sha256')!=manifest['candidate_sha'] or f.get('source_eval_sha256')!=proof['candidate']['sha256'] or not f.get('active_decisions') or sum(f['attribution'].values())!=f['active_decisions']:raise ValueError('per-decision attribution missing, stale, or not exhaustive')
        if manifest.get('schema')=='katatank-batch-manifest-v2' and summ.get('source_eval_sha256')!=proof['candidate']['sha256']:raise ValueError('safety report not linked to candidate eval')
        if is_hybrid:
            if manifest['baseline_sha']!=manifest['candidate_sha'] or train.get('schema')!='katatank-inference-only-v1' or train.get('optimizer_steps')!=0 or train.get('repair')!=repair or train.get('weight_origin_file')!=proof['weight_origin']['file'] or train.get('weight_origin_sha256')!=proof['weight_origin']['sha256']:raise ValueError('hybrid is inference-only; frozen weights provenance required')
            if obj['weight_origin'].get('candidate_sha256',obj['weight_origin'].get('checkpoint_sha256'))!=manifest['candidate_sha']:raise ValueError('hybrid origin checkpoint mismatch')
            if f.get('schema')!='katatank-hybrid-funnel-v1':raise ValueError('dedicated hybrid audit required')
            for z in b.values():
                expected=(performance_binding(manifest['candidate_sha'],z['source'],'on') if performance else binding(manifest['candidate_sha'],z['source']))
                if z['source'].get('fire_profile')!=PARAMS['fire_profile'] or z.get('policy_binding')!=expected or z.get('policy_binding')!=f.get('policy_binding') or (performance and not expected_policy(z,manifest['candidate_sha'],'on')):raise ValueError('hybrid exact policy binding mismatch')
        if performance:
            fb=obj['baseline_funnel']
            if f.get('decision_cache')!='on' or fb.get('decision_cache')!='off' or fb.get('schema')!='katatank-hybrid-funnel-v1' or fb.get('model_sha256')!=manifest['baseline_sha'] or fb.get('source_eval_sha256')!=proof['baseline']['sha256'] or sum(fb['attribution'].values())!=fb.get('active_decisions') or not fb.get('active_decisions'):raise ValueError('explicit off/on diagnostic binding required')
            for z in a.values():
                if not expected_policy(z,manifest['baseline_sha'],'off') or z.get('policy_binding')!=fb.get('policy_binding') or z['source'].get('fire_profile')!=PARAMS['fire_profile']:raise ValueError('off-arm policy binding mismatch')
        if learning:
            if scope!='Baby-native-development' or not roster['registered_original_starts'] or manifest['baseline_sha']!=LEARN_WEIGHTS['root-only'] or manifest['candidate_sha']!=LEARN_WEIGHTS['root-plus-own']:raise ValueError('learning original development scope/weights')
            if proof['baseline_train_report']['sha256']!=LEARN_REPORTS['root-only'] or proof['candidate_train_report']['sha256']!=LEARN_REPORTS['root-plus-own']:raise ValueError('immutable training reports')
            verify_learning_reports(obj['baseline_train_report'],obj['candidate_train_report'])
            if train.get('schema')!='katatank-frozen-learning-preflight-v1' or train.get('repair')!=LEARNING_REPAIR or train.get('model_hashes')!=LEARN_WEIGHTS or train.get('training_report_sha256')!=LEARN_REPORTS or train.get('initial_weight_sha256')!=LEARN_INIT or train.get('optimizer_steps_this_round')!=0 or train.get('root_rows')!=239 or train.get('aux_rows')!=696 or train.get('dev_sha256')!=LEARN_DEV:raise ValueError('complete frozen preflight required')
            files=train['sample_files']
            if len(files)!=73 or len(train.get('sample_manifest',{}))!=67 or not set(LEARN_WEIGHTS.values())<=set(files.values()) or not set(LEARN_REPORTS.values())<=set(files.values()) or not set(train['sample_manifest'].values())<=set(files.values()):raise ValueError('sample/checkpoint coverage')
            for name,sha in files.items():
                p=(base/name).resolve()
                if base not in p.parents or digest(p.read_bytes())!=sha:raise ValueError('learning sample changed')
            fb=obj['baseline_funnel']
            if archived:
                for records,mode,arm in ((a,'root-only','baseline'),(b,'root-plus-own','candidate')):
                    name='archive_original_'+arm;old=obj[name];indexed={match_key(z):z for z in old}
                    if proof[name]['sha256']!=LEARN_ARCHIVE_SHA[mode] or len(old)!=16 or set(indexed)!=set(records):raise ValueError('archive original keys/hash')
                    for k,z in records.items():
                        if z!=learn_archive_row(indexed[k],mode,train['source']):raise ValueError('archive derivative differs from original')
                        if z['outcome']!='invalid':
                            g,_,__,seat=k;tape=Path(str(base/proof[name]['file'])+'.tapes')/(g+'-'+str(seat)+'.json')
                            if digest(tape.read_bytes())!=indexed[k]['tape_file_sha256']:raise ValueError('original archive tape changed')
            for records,fn,mode,arm in ((a,fb,'root-only','baseline'),(b,f,'root-plus-own','candidate')):
                if fn.get('schema')!='katatank-pure-nn-learning-funnel-v1' or fn.get('learning_arm')!=mode or fn.get('model_sha256')!=LEARN_WEIGHTS[mode] or fn.get('source_eval_sha256')!=proof[arm]['sha256'] or not fn.get('active_decisions') or sum(fn['attribution'].values())!=fn['active_decisions']:raise ValueError('pure NN diagnostic binding')
                for z in records.values():
                    bind=learn_binding(LEARN_WEIGHTS[mode],z['source'],mode)
                    if z['source'].get('dirty') is not False or (z.get('audit_source')!=train['source'] if archived else z['source']!=train['source']) or fn.get('archive_ingest') is not archived or fn.get('audit_source')!=train['source'] or z.get('learning_arm')!=mode or z.get('prep_profile')!='fixed-scout' or z.get('feature_schema')!=LEARN_FEATURE or z.get('training_profile')!=LEARN_FIRE or z.get('profile_ablation') is not False or z.get('policy_binding')!=bind or fn.get('policy_binding')!=bind or (z['outcome']!='invalid' and z.get('tape_policy_sha256')!=learn_tape_binding(bind,z['tape_file_sha256'],z['trace_sha256'])):raise ValueError('pure NN arm/tape binding')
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
        if not ci.get('tree') or not ci.get('run') or (not ci.get('jobs') and not (ci.get('conclusion')=='startup_failure' and ci.get('executed_jobs')==0)):raise ValueError('missing independent CI health')
        if ({train['source']['tree']} if archived else set(z['source']['tree'] for z in b.values()))!={ci['tree']}:raise ValueError('CI tree differs from evaluated tree')
        if manifest.get('schema')!='katatank-batch-manifest-v2':raise ValueError('legacy manifest: cannot promote; repeat under v2 evidence contract')
        hybrid_windows=verified_tapes(dict(manifest,_learning_arm='root-plus-own') if learning else dict(manifest,_cache_arm='on') if performance else manifest,base,proof,a,b,f)
        if (is_hybrid or learning) and (f.get('verified_action_decisions')!=sum(z['calls'][z['seat']] for z in b.values() if z['outcome']!='invalid') or f.get('metrics',{}).get('actual_emitted',0)!=shots):raise ValueError('hybrid action or actual spawn coverage mismatch')
        performance_speed=True;off_safety_clean=True;historical_failures=[]
        if performance or learning:
            swapped=dict(proof,baseline=proof['candidate'],candidate=proof['baseline'],funnel=proof['baseline_funnel'])
            verified_tapes(dict(manifest,_learning_arm='root-only') if learning else dict(manifest,_cache_arm='off'),base,swapped,b,a,fb)
            off_safety_clean=verify_baseline_safety(obj['baseline_safety'],a,proof['baseline']['sha256'])
            if fb.get('verified_action_decisions')!=sum(z['calls'][z['seat']] for z in a.values() if z['outcome']!='invalid') or fb.get('metrics',{}).get('actual_emitted',0)!=obj['baseline_safety']['own_shots']:raise ValueError('off-arm action or emission coverage mismatch')
            if performance:performance_speed,historical_failures=verify_history_and_replay(base,proof,obj['historical_baseline'],obj['replay'],a,b,manifest['candidate_sha'])
        ci_ok,ci_why=verify_ci(ci,{k:dict(z,source=train['source']) for k,z in b.items()} if archived else b);controls_ok=verify_controls(obj.get('controls',{}),b,base)
        timed=aa+bb
        failure_rows=[]
        for arm,records in [('baseline',a),('candidate',b)]:
            for key,z in records.items():
                peaks=z.get('peak_ms',[])
                over=[dict(seat=i,actor='own' if i==key[-1] else 'opponent',peak_ms=float(ms)) for i,ms in enumerate(peaks) if ms>100]
                if z['outcome']=='invalid' or over or z.get('native_fallback_frames',0):
                    failure_rows.append(dict(arm=arm,map_sha256=key[0],setup_sha256=key[1],seed=key[2],candidate_seat=key[-1],tick=z.get('tick'),invalid=z.get('invalid'),peak_ms=peaks,over_deadline=over,deadline_ms=100,native_fallback_frames=z.get('native_fallback_frames'),tape_file_sha256=z.get('tape_file_sha256')))
        strict=len(b)>=16 and not timed and all(z['valid'] and not z.get('unknown_projectiles') for z in details)
        hitmaps={z['map'] for z in details if z['valid'] and z['own_shots'] and z['hit_opponent_events']};windows={z['map'] for z in details if z['valid'] and z['contact_certificate_frames']};wins=[k for k,z in b.items() if z['outcome']=='win']
        if is_hybrid or learning:windows=hybrid_windows
        clean=strict and self_n==0 and death==0;off=clean and len(hitmaps)>=2
        states={'EVIDENCE':(True,'Required artifact digests, model, pair and scope matched.'),'PERFORMANCE':(strict and (not performance or performance_speed and off_safety_clean and self_n==0 and death==0),f'{timed} invalid/fallback/timeout across '+('archived arms; zero new games.' if archived else 'tested arms.')+(f' Exact historical action replay speed benefit={performance_speed}; off-arm safety={off_safety_clean}; historical failure retained.' if performance else '')),'SELF_HIT':(off and controls_ok,f'independent controls={controls_ok}; {self_n} own hits; {death} selfshot deaths; {len(hitmaps)} maps with enemy hits.'),'NO_FIRE':(off,f'{shots} actual shots, {hits} hits, {len(hitmaps)} distinct maps with verified hits.'),'NO_WINDOW':(off and len(windows)>=2,f'{len(windows)} maps with a certified opportunity; causes: '+json.dumps(f['attribution'],sort_keys=True)),'NATIVE_WINS':(roster['registered_original_starts'] and off and len({k[0] for k in wins})>=2 and len({k[-1] for k in wins})==2,f'{dict(w)}; registered original starts={roster["registered_original_starts"]}; need wins on >=2 normal maps across both seats.'),'UPSTREAM':(ci_ok,ci_why)}
        if is_hybrid or manifest.get('repair')=='timing-physics-v1':states['NN_ONLY_FIRE']=(not is_hybrid and off,'Frozen-weight movement wrapper cannot prove pure-network progress.' if is_hybrid else f'Pure trained deployment: {hits} enemy hits across {len(hitmaps)} maps.')
        if learning:
            old_hits=obj['baseline_safety']['hits_on_opponent'];old_wins=obj['baseline_safety']['WDL'].get('win',0)
            states['NN_ONLY_FIRE']=(not archived and off and off_safety_clean and (hits>old_hits or len(wins)>old_wins),f'Pure fixed-scout NN archive={archived}, new games={0 if archived else 32}: root-only {old_hits} hits/{old_wins} wins; root-plus-own {hits} hits/{len(wins)} wins on {len(hitmaps)} hit maps. Require real improvement and at least two hit maps, zero self harm and both arms valid.')
        out={k:issue(k,'verified' if passed else 'open',why,proof,scope) for k,(passed,why) in states.items()}
        if learning:
            for name,z in out.items():
                if name not in ('EVIDENCE','NN_ONLY_FIRE') and z['state']=='verified':z['state']='unknown';z['diagnosis']+=' Learning-only ablation cannot promote another independent issue.'
        if performance:
            for name,z in out.items():
                if name not in ('EVIDENCE','PERFORMANCE') and z['state']=='verified':
                    z['state']='unknown';z['diagnosis']+=' Performance-only ablation cannot promote this independent issue.'
            out['PERFORMANCE']['historical_failures']=historical_failures
            out['PERFORMANCE']['replay_speed_improvement']=performance_speed
        if failed_stages:
            # Stage logs have verified hashes, but nonzero execution is not a
            # complete pass. All computed positives are withheld; actual
            # failures remain visible and any earlier green gets demoted.
            for z in out.values():
                if z['state']=='verified':z['state']='unknown'
            out['EVIDENCE'].update(state='open',diagnosis='Verified artifact linkage; recorded stage failure: '+json.dumps(failed_stages,sort_keys=True),integrity='verified',execution='failed')
            if not self_n and not death:out['SELF_HIT']['state']='unknown'
        else:out['EVIDENCE'].update(integrity='verified',execution='completed')
        out['PERFORMANCE']['observed_failures']=failure_rows
        if failure_rows:
            out['PERFORMANCE']['diagnosis']+=' Recorded failure locations: '+json.dumps(failure_rows,sort_keys=True)
            out['PERFORMANCE']['next_repair_intent']='Profile the retained exact candidate and opponent decisions separately around recorded map/setup/seed/seat/tick; if original partial tape exists replay only that prefix with same frozen source and parameters. Without tape, label any new serial same-map rerun as a diagnostic, not reproduction. Preserve original failure and 100 ms gate; do not substitute retry for official result.'
        observed=dict(roster=roster,win_observation_kind='registered-standard-development' if roster['registered_original_starts'] else 'nonstandard-only',nonstandard_win_count=0 if roster['registered_original_starts'] else len(wins),archive_ingest=archived,new_games=(0 if archived else (2*manifest['expected_games'] if learning or performance else None)),valid=valid,expected_games=manifest['expected_games'],WDL=dict(w),own_shots=shots,hits_on_opponent=hits,self_hits=self_n,selfshot_deaths=death,failed_stages=failed_stages)
        for z in out.values():z['observed']=observed
        for z in out.values():z['assessment_subject']=dict(kind='frozen-own-hybrid' if is_hybrid else 'tested-network',weight=manifest['candidate_sha'],code=next(iter(b.values()))['source'].get('commit'),policy_sha256=f.get('policy_binding',{}).get('policy_sha256'))
        return out,proof,not failed_stages
    except (ValueError,KeyError,TypeError,IndexError,OSError) as ex:return {'EVIDENCE':dict(issue('EVIDENCE','open',str(ex),proof,scope),integrity='unverified',execution='unknown')},proof,False
def review_source():
    root=Path(__file__).resolve().parent.parent
    def git(*args):return subprocess.check_output(['git','-C',str(root),*args])
    return dict(commit=git('rev-parse','HEAD').decode().strip(),tree=git('rev-parse','HEAD^{tree}').decode().strip(),
                dirty=bool(git('status','--porcelain')),tracked_diff_sha256=digest(git('diff','--binary','HEAD','--')),
                analyzer_sha256=digest(Path(__file__).read_bytes()))
def next_open(issues):
    return [k for k,v in sorted(issues.items(),key=lambda item:(item[1]['priority'],item[0])) if v['state'] in ('open','unknown')]
def review_overlay(store,manifest):
    """Non-promoting review of the current immutable receipt, no new match."""
    mp=Path(manifest).resolve();raw=mp.read_bytes();m=json.loads(raw);rid=m.get('round_id')
    with locked(store) as s:
        q=meta(s)
        if q.get('lease'):raise ValueError('active lease blocks migration')
        if not rid or rid!=q['last_round']:raise ValueError('review requires latest receipt')
        f=s/('receipt-'+rid+'.json');rr=f.read_bytes();rec=json.loads(rr)
        if rec['round_id']!=rid or rec['revision']!=q['revision'] or rec['manifest_sha256']!=digest(raw):raise ValueError('receipt/manifest/revision mismatch')
        if rec['complete']:raise ValueError('only recorded incomplete rounds are reviewable')
        if q.get('review'):
            ref=q['review'];doc=(s/ref['file']).read_bytes()
            if digest(doc)!=ref['sha256']:raise ValueError('review pointer digest mismatch')
            review=json.loads(doc)
            if review['receipt_sha256']!=digest(rr) or review['manifest_sha256']!=digest(raw) or review['issues']!=q['issues']:raise ValueError('review pointer binding mismatch')
            return review
        if rec['issues']!=q['issues']:raise ValueError('queue differs from immutable receipt')
        # Require original parent/claim relationship, not merely user-supplied round ID.
        if rec['revision']>1:
            parent=m.get('parent')
            if not isinstance(parent,str) or not re.fullmatch('[a-zA-Z0-9_-]{1,80}',parent):raise ValueError('invalid previous parent')
            prev=json.loads((s/('receipt-'+parent+'.json')).read_bytes())
            if prev['round_id']!=parent or prev['revision']!=rec['revision']-1:raise ValueError('incorrect previous revision')
            if not any(c.get('claim_id')==m.get('claim_id') and c.get('parent')==parent and c.get('revision')==prev['revision'] and c.get('round_id')==rid for c in q['claims']):raise ValueError('original claim missing')
        issues,proof,complete=derive(m,mp.parent)
        ev=issues.get('EVIDENCE',{})
        if complete or ev.get('integrity')!='verified' or ev.get('execution')!='failed':raise ValueError('review requires independently linked recorded failure with full available evidence')
        merged=dict(q['issues'])
        for name,new in issues.items():
            if new['state']=='verified':raise ValueError('review cannot promote; use a fresh evaluated round')
            old=merged.get(name,{})
            z=dict(new,first_seen=old.get('first_seen',rid),last_checked=rid,review_only=True,
                   original_state=old.get('state'),original_receipt_sha256=digest(rr))
            merged[name]=z
        for name,old in list(merged.items()):
            if old.get('state')=='verified':
                merged[name]=dict(old,state='unknown',diagnosis='Verified status belongs to prior evidence; latest failed round cannot establish it.',review_only=True,original_state='verified',original_receipt_sha256=digest(rr))
        doc=dict(schema='katatank-failure-review-v1',round_id=rid,revision=q['revision'],original_parent=m.get('parent'),receipt_sha256=digest(rr),manifest_sha256=digest(raw),
                 original_complete=rec['complete'],original_issues=rec['issues'],issues=merged,evidence=proof,next=next_open(merged),source=review_source())
        # Immutable WAL: write review before queue pointer. If interrupted, only
        # the identical document can be reused (never replace a published review).
        name='review-'+rid+'-'+digest(json.dumps(doc,sort_keys=True,separators=(',',':')).encode())+'.json'
        path=s/name
        if path.exists():
            if json.loads(path.read_bytes())!=doc:raise ValueError('immutable review mismatch')
        else:atomic(path,doc)
        q['issues']=merged;q['review']=dict(file=name,sha256=digest(path.read_bytes()))
        atomic(s/'queue.json',q);return doc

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
        if q['last_round']:
            v=q.get('lease')
            if not v or any(v.get(k)!=m.get(k) for k in ('parent','scope','claim_id','issue','repair','round_id','recipe_sha256')) or v['revision']!=q['revision']:
                raise ValueError('round has not consumed its exact live issue/scope/recipe lease')
            if REPAIR_ISSUES.get(v['repair'])!=v['issue']:raise ValueError('unreviewed issue/repair binding')
        elif m.get('claim_id'):raise ValueError('bootstrap cannot consume a lease')
        issues,proof,complete=derive(m,base)
        # A fresh incomplete record invalidates previous green status; preserve its
        # history, but never let absent evidence stay green.
        if not complete:
            for k,old in q['issues'].items():
                if k not in issues and old.get('state')=='verified':
                    issues[k]=issue(k,'unknown','Current round lacks verified evidence; prior result is historical only.',proof,m.get('scope','2p-development'))
        for k,z in issues.items():
            old=q['issues'].get(k,{})
            z.update(first_seen=old.get('first_seen',rid),last_checked=rid)
            if old.get('state')=='open' and z['state']=='verified':z['closed_by']=rid
            q['issues'][k]=z
        q['revision']+=1;q['last_round']=rid;q['updated_utc']=stamp();q['lease']=None;q['schema']='katatank-open-queue-v2';q.pop('review',None)
        result=dict(round_id=rid,revision=q['revision'],manifest_sha256=key,complete=complete,issues=q['issues'],evidence=proof,closed=[k for k,v in issues.items() if v.get('closed_by')==rid],next=[k for k,v in sorted(q['issues'].items(),key=lambda kv:(kv[1]['priority'],kv[0])) if v['state'] in ('open','unknown')])
        # Pending write-ahead receipt before the queue pointer, then finish its
        # immutable publication. Restart can recover if the last rename failed.
        t=s/('pending-'+rid+'.json');atomic(t,result);atomic(s/'queue.json',q);os.replace(t,f);return result
def claim(store,issue_id=None,*,scope,repair,round_id,recipe_sha256,expected_basis=None):
    with locked(store) as s:
        q=meta(s)
        if not q['last_round']:raise ValueError('finalize a real round before starting')
        pred=s/('receipt-'+q['last_round']+'.json');pending=s/('pending-'+q['last_round']+'.json')
        if not pred.exists() and pending.exists():os.replace(pending,pred)
        rec=json.loads(pred.read_bytes())
        if rec['revision']!=q['revision']:raise ValueError('stale/corrupt receipt')
        if expected_basis is not None and expected_basis!=dict(parent=q['last_round'],revision=q['revision'],receipt_sha256=digest(pred.read_bytes()),review_sha256=q.get('review',{}).get('sha256')):raise ValueError('stale recipe basis under exclusive claim')
        if q.get('review'):
            ref=q['review'];raw=(s/ref['file']).read_bytes()
            if digest(raw)!=ref['sha256']:raise ValueError('review pointer digest mismatch')
            overlay=json.loads(raw)
            if overlay['round_id']!=q['last_round'] or overlay['revision']!=q['revision'] or overlay['receipt_sha256']!=digest(pred.read_bytes()) or overlay['issues']!=q['issues']:raise ValueError('review pointer binding mismatch')
            available=overlay['next']
        else:
            if rec['issues']!=q['issues']:raise ValueError('queue issues differ from immutable receipt')
            available=rec['next']
        if not available:raise ValueError('nothing open')
        pick=issue_id or available[0]
        if pick not in available:raise ValueError('not an open issue')
        if q['issues'][pick]['scope']!=scope:raise ValueError('scope differs from open issue')
        if REPAIR_ISSUES.get(repair)!=pick:raise ValueError('unreviewed repair')
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',round_id) or not re.fullmatch(r'[0-9a-f]{64}',recipe_sha256):raise ValueError('bad recipe identity')
        binding=dict(issue=pick,parent=q['last_round'],revision=q['revision'],scope=scope,repair=repair,round_id=round_id,recipe_sha256=recipe_sha256)
        old=q.get('lease')
        if old:
            if all(old.get(k)==v for k,v in binding.items()):return old
            raise ValueError('another active round lease; finish or archive it first')
        v=dict(**binding,claimed_utc=stamp(),module=q['issues'][pick]['module'],acceptance=q['issues'][pick]['acceptance'])
        v['claim_id']=digest(json.dumps(v,sort_keys=True).encode());q['claims'].append(v);q['lease']=v;atomic(s/'queue.json',q);return v
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('finalize','claim','status','diagnose','review'));p.add_argument('--store');p.add_argument('--manifest');p.add_argument('--issue');p.add_argument('--scope');p.add_argument('--repair');p.add_argument('--round-id');p.add_argument('--recipe-sha256');a=p.parse_args()
    if a.action=='diagnose':
        path=Path(a.manifest).resolve();raw=path.read_bytes();m=json.loads(raw)
        issues,proof,complete=derive(m,path.parent)
        print(json.dumps(dict(round_id=m['round_id'],manifest_sha256=digest(raw),diagnostic_only=True,complete=complete,issues=issues,evidence=proof),ensure_ascii=False,indent=2))
        raise SystemExit(0 if complete else 2)
    if not a.store:p.error('--store required except for read-only diagnose')
    r=review_overlay(a.store,a.manifest) if a.action=='review' else finalize(a.store,a.manifest) if a.action=='finalize' else claim(a.store,a.issue,scope=a.scope,repair=a.repair,round_id=a.round_id,recipe_sha256=a.recipe_sha256) if a.action=='claim' else meta(Path(a.store))
    print(json.dumps(r,ensure_ascii=False,indent=2))
    if a.action=='finalize' and not r['complete']:raise SystemExit(2)
if __name__=='__main__':main()
