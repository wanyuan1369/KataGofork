"""Synthetic evidence contract fixtures only (no actual games or opponent runs)."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from katatank.baby7_worker import FILE_SHA,ELF_SHA
from katatank.duel_feedback import atomic,claim,finalize,derive,CI_REQUIRED,CONTROL_REQUIRED,meta
from katatank.duel_cycle import execute
H=lambda b:hashlib.sha256(b).hexdigest()
enc=lambda x:json.dumps(x).encode()
class Feedback(unittest.TestCase):
 def setUp(self):
    self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
    self.d=Path(self.tmp.name);self.s=self.d/'queue';self.p=self.d/'m.json'
 def lease(self,issue='EVIDENCE',round_id='b',scope='test-only',recipe='evidence-recheck-v1'):
    return claim(self.s,issue,scope=scope,repair=recipe,round_id=round_id,recipe_sha256='1'*64)
 def test_fail_closed_and_consume(self):
    m=dict(schema='katatank-batch-manifest-v2',round_id='a',parent=None,expected_games=2,scope='test-only',baseline_sha='a'*64,candidate_sha='b'*64,files={});atomic(self.p,m)
    z=finalize(self.s,self.p);self.assertFalse(z['complete']);self.assertEqual(z['next'],['EVIDENCE'])
    self.assertEqual(finalize(self.s,self.p)['revision'],1)
    m.update(round_id='b',parent='a');atomic(self.p,m)
    with self.assertRaises(ValueError):finalize(self.s,self.p)
    c=self.lease();self.assertEqual(c,self.lease())
    with self.assertRaises(ValueError):self.lease(round_id='c')
    m.update({k:c[k] for k in ('claim_id','issue','repair','recipe_sha256')});atomic(self.p,m)
    for key,wrong in [('scope','wrong'),('issue','NO_FIRE'),('repair','timing-physics-v1'),('round_id','c'),('parent','old'),('recipe_sha256','0'*64)]:
        q=dict(m);q[key]=wrong;atomic(self.p,q)
        with self.assertRaises(ValueError):finalize(self.s,self.p)
    atomic(self.p,m);self.assertEqual(finalize(self.s,self.p)['revision'],2)
 def fixture(self,case='pass'):
    d=self.d;g=['%064x'%i for i in range(8)];dec=[];detail=[]
    def logs(arm,model):
        folder=d/(arm+'.tapes');folder.mkdir()
        rs=[]
        for i,k in enumerate(g):
            for seat in (0,1):
                fire=case!='zero_shot';acts=[{},{}];acts[seat]['fire']=fire
                tape=enc([[60,acts]]);(folder/(k+'-'+str(seat)+'.json')).write_bytes(tape)
                loss=case=='all_loss';score=0 if loss else 100
                r=dict(map_sha256=k,setup_sha256=k,seed=i,seat=seat,model_sha256=model,outcome='loss' if loss else 'win',invalid=None,opponent=dict(file=FILE_SHA,library=ELF_SHA,native=True,clock=True),native_fallback_frames=0,peak_ms=[3,10],terminal_state_sha256='a'*64,scores=[score,100-score] if seat==0 else [100-score,score],source={'tree':'c'*40,'commit':'d'*40,'dirty':False},calls=[1,1],tape_file_sha256=H(tape),trace_sha256=H(json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n'))
                if arm=='candidate' and i==0 and seat==0:
                    if case=='fallback':r['native_fallback_frames']=1
                    if case=='timeout':r['peak_ms']=[110,1]
                    if case=='dirty':r['source']['dirty']=True
                rs.append(r)
                if arm=='candidate':
                    dec.append(dict(map=k,seat=seat,tick=60,requested=fire,reason='certified'))
                    detail.append(dict(map=k,seat=seat,valid=True,outcome=r['outcome'],own_shots=int(fire),self_hit_events=[{}] if case=='self_hit' and i==0 and seat==0 else [],hit_opponent_events=[{}] if fire else [],fatal_selfshot=False,contact_certificate_frames=1))
        return b'\n'.join(map(enc,rs))
    bl=logs('baseline','a'*64);ca=logs('candidate','b'*64)
    n=16;dr=b'\n'.join(map(enc,dec));(d/'decisions.jsonl').write_bytes(dr)
    ci=dict(tree='c'*40,commit='d'*40,run=1,jobs={k:'success' for k in CI_REQUIRED},executed_jobs=len(CI_REQUIRED),conclusion='success',live_three_way_pass=True,independent_semantics_executed=True)
    ci['controller_staging']=dict(valid=True,run=51934882000,job=160572084587,commit='27fd3badfe90f3f8547c5b0dbf6e188c4461839b',scope='controller-staging-only')
    (d/'control-log.txt').write_bytes(b'synthetic controls fixture')
    controls=dict(evidence_file='control-log.txt',tree='c'*40,commit='d'*40,independent=True,authority='synthetic-independent-fixture',evidence_sha256=H(b'synthetic controls fixture'),controls={x:'success' for x in CONTROL_REQUIRED})
    if case=='ci_red':ci['jobs']['compare']='failure'
    if case=='ci_missing':ci['jobs'].pop('compare');ci['executed_jobs']-=1
    if case=='ci_wrong_sha':ci['commit']='f'*40
    if case=='ci_startup':ci.update(conclusion='startup_failure',executed_jobs=0,jobs={'workflow startup':'startup_failure'},startup_reason='Please verify your email address to run GitHub Actions workflows.')
    if case=='controls_missing':controls['controls'].pop('wall-reflection-positive')
    entries={'baseline':bl,'candidate':ca,'safety':enc(dict(source_eval_sha256=H(ca),details=detail,WDL={'loss' if case=='all_loss' else 'win':n},valid=n,self_hits=sum(len(x['self_hit_events']) for x in detail),selfshot_deaths=0,own_shots=sum(x['own_shots'] for x in detail),hits_on_opponent=sum(len(x['hit_opponent_events']) for x in detail))),'training':enc(dict(candidate_sha256='b'*64)),'funnel':enc(dict(model_sha256='b'*64,source_eval_sha256=H(ca),active_decisions=n,attribution={'certified':n},decisions_sha256=H(dr))),'ci':enc(ci),'controls':enc(controls)}
    for key,val in entries.items():(d/key).write_bytes(val)
    m=dict(schema='katatank-batch-manifest-v2',round_id='a',parent=None,scope='test-only',expected_games=16,baseline_sha='a'*64,candidate_sha='b'*64,files={k:{'file':k,'sha256':H(v)} for k,v in entries.items()})
    if case=='tamper':(d/'candidate').write_bytes(ca+b' ')
    if case=='tape_tamper':(d/'candidate.tapes'/(g[0]+'-0.json')).write_bytes(b'[]')
    if case=='decision_tamper':(d/'decisions.jsonl').write_bytes(b'{}')
    if case=='legacy':m['schema']='katatank-batch-manifest-v1'
    atomic(self.p,m);return m
 def check_failure(self,case,blocked,complete=True):
    self.fixture(case);r=finalize(self.s,self.p)
    self.assertEqual(r['complete'],complete);self.assertIn(blocked,r['next'])
 def test_positive(self):
    self.fixture();r=finalize(self.s,self.p);self.assertTrue(r['complete']);self.assertEqual(r['next'],['NATIVE_WINS']);self.assertEqual(r['issues']['NATIVE_WINS']['observed']['nonstandard_win_count'],16)
 def test_only_registered_standard_roster_can_pass_native_wins(self):
    from katatank.duel_development_roster import SCOPE,fingerprint
    m=self.fixture();m['scope']=SCOPE;atomic(self.p,m)
    # Lightweight **synthetic** positive-control corpus; do not expose a production override.
    keys=[('%064x'%i,'%064x'%i,i,j) for i in range(8) for j in (0,1)]
    with patch('katatank.duel_development_roster.ORIGINAL_EIGHT_DOUBLE_SEAT',fingerprint(keys)):
        r=finalize(self.s,self.p)
    self.assertFalse(r['next']);self.assertTrue(r['issues']['NATIVE_WINS']['observed']['roster']['registered_original_starts'])
 def test_ci_wrong_sha(self):self.check_failure('ci_wrong_sha','UPSTREAM')
 def test_ci_missing_required(self):self.check_failure('ci_missing','UPSTREAM')
 def test_ci_red(self):self.check_failure('ci_red','UPSTREAM')
 def test_ci_zero_startup(self):self.check_failure('ci_startup','UPSTREAM')
 def test_native_fallback(self):self.check_failure('fallback','PERFORMANCE')
 def test_timeout(self):self.check_failure('timeout','PERFORMANCE')
 def test_self_damage(self):self.check_failure('self_hit','SELF_HIT')
 def test_zero_fire(self):self.check_failure('zero_shot','NO_FIRE')
 def test_all_lose(self):self.check_failure('all_loss','NATIVE_WINS')
 def test_controls_missing(self):self.check_failure('controls_missing','SELF_HIT')
 def test_tamper(self):self.check_failure('tamper','EVIDENCE',False)
 def test_tape_tamper(self):self.check_failure('tape_tamper','EVIDENCE',False)
 def test_decision_tamper(self):self.check_failure('decision_tamper','EVIDENCE',False)
 def test_dirty(self):self.check_failure('dirty','EVIDENCE',False)
 def test_legacy_no_promotion(self):self.check_failure('legacy','EVIDENCE',False)
 def test_failed_round_invalidates_green(self):
    m=self.fixture('zero_shot');r=finalize(self.s,self.p);self.assertEqual(r['issues']['PERFORMANCE']['state'],'verified')
    c=self.lease('NO_FIRE',recipe='timing-physics-v1')
    m.update({k:c[k] for k in ('claim_id','issue','repair','recipe_sha256','round_id','parent')});m['files']={};atomic(self.p,m)
    r=finalize(self.s,self.p);self.assertEqual(r['issues']['PERFORMANCE']['state'],'unknown');self.assertIn('PERFORMANCE',r['next'])
 def test_wal_recovery(self):
    self.fixture();r=finalize(self.s,self.p)
    (self.s/'receipt-a.json').rename(self.s/'pending-a.json')
    self.assertEqual(finalize(self.s,self.p)['manifest_sha256'],r['manifest_sha256'])
    self.assertTrue((self.s/'receipt-a.json').is_file())
 def test_timeout_stage_is_durable(self):
    import subprocess
    self.fixture('zero_shot');finalize(self.s,self.p)
    rp=self.d/'retry.json';(self.d/'base.ckpt').write_bytes(b'fixture')
    r=dict(round_id='retry',repair='timing-physics-v1',issue='NO_FIRE',scope='test-only',map_start=0,map_count=8,baseline_checkpoint='base.ckpt',baseline_log='baseline',baseline_train='training',train_maps='training',dev_maps='candidate',opponent='training',ci='ci')
    atomic(rp,r)
    with patch('katatank.duel_cycle.subprocess.run',side_effect=subprocess.TimeoutExpired(['fake'],1200)):
        receipt=execute(rp,self.s)
    self.assertFalse(receipt['complete']);self.assertEqual(receipt['revision'],2)
    steps=json.loads((self.d/'retry'/'steps.json').read_bytes())
    self.assertEqual(steps[0]['reason'],'timeout');self.assertEqual(steps[0]['exit'],124)
    self.assertEqual(steps[0]['log_sha256'],H((self.d/'retry'/'training.log').read_bytes()))
    self.assertIsNone(meta(self.s).get('lease'))
 def test_invalid_recipe_no_orphan_claim(self):
    self.fixture('zero_shot');finalize(self.s,self.p)
    rp=self.d/'bad.json';r=dict(round_id='bad',repair='timing-physics-v1',issue='NO_FIRE',map_count=8,baseline_checkpoint='../outside')
    atomic(rp,r)
    with self.assertRaises(ValueError):execute(rp,self.s)
    self.assertIsNone(meta(self.s).get('lease'));self.assertFalse((self.d/'bad').exists())

 def hybrid_fixture(self,case='pass'):
    from katatank.duel_hybrid_binding import REPAIR,PARAMS,binding
    m=self.fixture();m['repair']=REPAIR;m['issue']='NO_WINDOW';m['baseline_sha']=m['candidate_sha']
    def save(k,raw):
        (self.d/k).write_bytes(raw);m['files'][k]=dict(file=k,sha256=H(raw))
    stages=[]
    for stage in ['paired','safety','diagnosis']:
        raw=(stage+' fixture log').encode();(self.d/(stage+'.log')).write_bytes(raw);stages.append(dict(stage=stage,reason='exit',exit=0,log_sha256=H(raw)))
    if case=='stage_error':stages[-1]['exit']=124
    if case=='log_mismatch':stages[0]['log_sha256']='0'*64
    save('stages',enc(stages))
    a=[json.loads(z) for z in (self.d/'baseline').read_bytes().splitlines()]
    for r in a:r['model_sha256']=m['candidate_sha']
    save('baseline',b'\n'.join(map(enc,a)))
    b=[json.loads(z) for z in (self.d/'candidate').read_bytes().splitlines()]
    for r in b:
        r['source']['fire_profile']=PARAMS['fire_profile'];r['policy_binding']=binding(m['candidate_sha'],r['source'])
    bind=b[0]['policy_binding']
    if case=='policy_mismatch':b[0]['policy_binding']=dict(bind,style='other')
    save('candidate',b'\n'.join(map(enc,b)))
    w=enc(dict(candidate_sha256=m['candidate_sha']));save('weight_origin',w)
    train=dict(schema='katatank-inference-only-v1',candidate_sha256=m['candidate_sha'],weight_origin_file='weight_origin',weight_origin_sha256=H(w),optimizer_steps=1 if case=='optimizer_steps' else 0,repair=REPAIR)
    save('training',enc(train))
    safety=json.loads((self.d/'safety').read_bytes());safety['source_eval_sha256']=m['files']['candidate']['sha256'];save('safety',enc(safety))
    dec=[json.loads(z) for z in (self.d/'decisions.jsonl').read_bytes().splitlines()]
    for z in dec:z.update(action={'fire':True},reconstructed_action={'fire':True},policy_sha256=bind['policy_sha256'],certified_window=True,selected_certificate='forward-contact',emitted=1)
    if case=='action_mismatch':dec[0]['reconstructed_action']={}
    if case=='uncertified':dec[0]['selected_certificate']=None
    if case=='wrong_emit':dec[0]['emitted']=0
    dr=b'\n'.join(map(enc,dec));(self.d/'decisions.jsonl').write_bytes(dr)
    f=json.loads((self.d/'funnel').read_bytes());f.update(schema='katatank-hybrid-funnel-v1',source_eval_sha256=m['files']['candidate']['sha256'],decisions_sha256=H(dr),policy_binding=bind,verified_action_decisions=16,metrics={'actual_emitted':16})
    save('funnel',enc(f));atomic(self.p,m);return m
 def test_nonzero_after_artifacts_cannot_verify(self):
    self.hybrid_fixture('stage_error');self.assertFalse(finalize(self.s,self.p)['complete'])
 def test_altered_stage_log_cannot_verify(self):
    self.hybrid_fixture('log_mismatch');self.assertFalse(finalize(self.s,self.p)['complete'])
 def test_hybrid_valid_structure(self):
    self.hybrid_fixture();r=finalize(self.s,self.p)
    self.assertTrue(r['complete']);self.assertNotIn('NO_WINDOW',r['next'])
 def test_successful_hybrid_does_not_close_network_only(self):
    self.hybrid_fixture();r=finalize(self.s,self.p);self.assertIn('NN_ONLY_FIRE',r['next']);self.assertEqual(r['issues']['NO_WINDOW']['assessment_subject']['kind'],'frozen-own-hybrid')
 def test_hybrid_wrong_action(self):
    self.hybrid_fixture('action_mismatch');self.assertFalse(finalize(self.s,self.p)['complete'])
 def test_hybrid_wrong_policy(self):
    self.hybrid_fixture('policy_mismatch');self.assertFalse(finalize(self.s,self.p)['complete'])
 def test_hybrid_wrong_emission(self):
    self.hybrid_fixture('wrong_emit');self.assertFalse(finalize(self.s,self.p)['complete'])
 def test_hybrid_uncertified_request(self):
    self.hybrid_fixture('uncertified');self.assertFalse(finalize(self.s,self.p)['complete'])
 def test_hybrid_false_training(self):
    self.hybrid_fixture('optimizer_steps');self.assertFalse(finalize(self.s,self.p)['complete'])
 def test_hybrid_recipe_dispatches_no_training(self):
    from katatank.duel_hybrid_binding import REPAIR
    self.fixture('zero_shot');finalize(self.s,self.p)
    rp=self.d/'hybrid.json';base=self.d/'base.ckpt';base.write_bytes(b'fixture')
    atomic(self.d/'origin.json',dict(candidate_sha256=H(base.read_bytes())))
    r=dict(round_id='hybrid',repair=REPAIR,issue='NO_WINDOW',scope='test-only',map_start=0,map_count=8,baseline_checkpoint='base.ckpt',baseline_log='baseline',weight_origin='origin.json',dev_maps='candidate',opponent='training',ci='ci')
    atomic(rp,r)
    with patch('katatank.duel_cycle.subprocess.run',return_value=type('R',(),{'returncode':0})()) as run:
        receipt=execute(rp,self.s)
    self.assertFalse(receipt['complete'])
    self.assertEqual([c.args[0][2] for c in run.call_args_list],['katatank.duel_public_guide','katatank.duel_safety_gate','katatank.duel_hybrid_funnel'])
    self.assertEqual(json.loads((self.d/'hybrid'/'frozen-weight-origin.json').read_bytes())['optimizer_steps'],0)

 def test_stage_failure_preserves_observed_and_withholds_positive(self):
    self.hybrid_fixture('stage_error');r=finalize(self.s,self.p)
    self.assertFalse(r['complete']);self.assertEqual(r['issues']['EVIDENCE']['integrity'],'verified')
    self.assertEqual(r['issues']['EVIDENCE']['execution'],'failed')
    self.assertEqual(r['issues']['PERFORMANCE']['state'],'unknown')
    self.assertEqual(r['issues']['SELF_HIT']['state'],'unknown')
    self.assertEqual(r['issues']['NATIVE_WINS']['observed']['WDL'],{'win':16})
    self.assertFalse(r['closed'])
 def test_stage_integrity_failure_not_execution_failure(self):
    self.hybrid_fixture('log_mismatch');r=finalize(self.s,self.p)
    self.assertEqual(r['issues']['EVIDENCE']['integrity'],'unverified')
    self.assertEqual(r['issues']['EVIDENCE']['execution'],'unknown')
    self.assertNotIn('observed',r['issues']['EVIDENCE'])
 def test_nonzero_stage_dry_run_does_not_change_receipt(self):
    m=self.hybrid_fixture('stage_error');r=finalize(self.s,self.p)
    before=(self.s/'receipt-a.json').read_bytes();queue=(self.s/'queue.json').read_bytes()
    issues,proof,complete=derive(m,self.d)
    self.assertFalse(complete);self.assertEqual(issues['EVIDENCE']['execution'],'failed')
    self.assertEqual(before,(self.s/'receipt-a.json').read_bytes());self.assertEqual(queue,(self.s/'queue.json').read_bytes())
 def test_stage_failure_keeps_observed_self_hit(self):
    m=self.hybrid_fixture('stage_error')
    safety=json.loads((self.d/'safety').read_bytes());safety['details'][0]['self_hit_events']=[{}];safety['self_hits']=1
    raw=enc(safety);(self.d/'safety').write_bytes(raw);m['files']['safety']['sha256']=H(raw);atomic(self.p,m)
    r=finalize(self.s,self.p)
    self.assertEqual(r['issues']['SELF_HIT']['state'],'open');self.assertEqual(r['issues']['SELF_HIT']['observed']['self_hits'],1)
 def test_review_immutable_idempotent_and_nonpromoting(self):
    from katatank.duel_feedback import review_overlay
    self.hybrid_fixture('stage_error');finalize(self.s,self.p)
    receipt=(self.s/'receipt-a.json').read_bytes()
    r=review_overlay(self.s,self.p);self.assertEqual(r,review_overlay(self.s,self.p))
    self.assertEqual(receipt,(self.s/'receipt-a.json').read_bytes())
    self.assertTrue(all(z['state']!='verified' for z in r['issues'].values()))
    self.assertIn('NN_ONLY_FIRE',r['next'])
    with self.assertRaises(ValueError):self.lease('NN_ONLY_FIRE',recipe='unimplemented')
 def test_review_blocks_valid_pass_and_active_lease(self):
    from katatank.duel_feedback import review_overlay
    self.hybrid_fixture();finalize(self.s,self.p)
    with self.assertRaises(ValueError):review_overlay(self.s,self.p)
 def test_review_blocks_fake_promotion_and_bad_binding(self):
    from katatank.duel_feedback import review_overlay
    m=self.hybrid_fixture('stage_error');finalize(self.s,self.p)
    changed=dict(m,round_id='future');atomic(self.p,changed)
    with self.assertRaises(ValueError):review_overlay(self.s,self.p)
    atomic(self.p,m)
    with patch('katatank.duel_feedback.derive',return_value=({'EVIDENCE':dict(state='verified',integrity='verified',execution='failed')},{},False)):
        with self.assertRaises(ValueError):review_overlay(self.s,self.p)
 def test_review_rejects_active_lease(self):
    from katatank.duel_feedback import review_overlay
    self.hybrid_fixture('stage_error');finalize(self.s,self.p)
    self.lease('EVIDENCE')
    with self.assertRaises(ValueError):review_overlay(self.s,self.p)
