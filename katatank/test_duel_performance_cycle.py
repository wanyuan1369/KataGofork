"""Synthetic/negative contract checks only; no native opponent or live queue."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import katatank.test_duel_feedback as feedback_fixtures
from katatank.duel_feedback import derive,finalize,atomic,meta
from katatank.duel_cycle import execute
from katatank.duel_performance_binding import PERFORMANCE_REPAIR,HISTORICAL_COMMIT,performance_binding,tape_binding
from katatank.duel_performance_verify import distribution
H=lambda b:hashlib.sha256(b).hexdigest()
enc=lambda x:json.dumps(x).encode()
rows=lambda p:list(map(json.loads,p.read_bytes().splitlines()))
def lines(a):return b'\n'.join(map(enc,a))
class PerformanceCycle(unittest.TestCase):
 def setUp(self):
    self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.d=Path(self.tmp.name);self.s=self.d/'queue';self.p=self.d/'m.json'
 def fixture(self,case='pass'):return feedback_fixtures.Feedback.fixture(self,case)
 def performance_fixture(self,case='pass'):
    m=feedback_fixtures.Feedback.hybrid_fixture(self);m.update(repair=PERFORMANCE_REPAIR,issue='PERFORMANCE')
    def save(k,raw,path=None):
        path=path or k;(self.d/path).write_bytes(raw);m['files'][k]=dict(file=path,sha256=H(raw))
    source=rows(self.d/'candidate')[0]['source'];model=m['candidate_sha']
    for arm,mode in [('baseline','off'),('candidate','on')]:
        rs=rows(self.d/arm);bind=performance_binding(model,source,mode)
        for r in rs:
            r['source']=dict(source);r['decision_cache']=mode;r['policy_binding']=bind;r['tape_policy_sha256']=tape_binding(bind,r['tape_file_sha256'],r['trace_sha256'])
        if case=='wrong_cache_flag' and arm=='candidate':rs[0]['decision_cache']='off'
        if case=='wrong_tape_bind' and arm=='candidate':rs[0]['tape_policy_sha256']='0'*64
        if case=='fresh_timeout' and arm=='baseline':rs[0]['peak_ms']=[110,5]
        if case=='arm_source' and arm=='baseline':rs[0]['source']=dict(source,commit='7'*40);rs[0]['policy_binding']=performance_binding(model,rs[0]['source'],mode)
        save(arm,lines(rs))
        dec=rows(self.d/'decisions.jsonl')
        for z in dec:z.update(decision_cache=mode,policy_sha256=bind['policy_sha256'])
        if case=='off_diagnosis_action' and arm=='baseline':dec[0]['reconstructed_action']={}
        if case=='trace_cache_flag' and arm=='candidate':dec[0]['decision_cache']='off'
        dr=lines(dec)
        f=json.loads((self.d/'funnel').read_bytes());f.update(source_eval_sha256=m['files'][arm]['sha256'],decisions_sha256=H(dr),decision_cache=mode,policy_binding=bind)
        s=json.loads((self.d/'safety').read_bytes());s.update(source_eval_sha256=m['files'][arm]['sha256'])
        if arm=='baseline':
            (self.d/'off-funnel').mkdir();(self.d/'off-funnel'/'decisions.jsonl').write_bytes(dr)
            save('baseline_funnel',enc(f),'off-funnel/report.json');save('baseline_safety',enc(s))
        else:
            (self.d/'decisions.jsonl').write_bytes(dr);save('funnel',enc(f));save('safety',enc(s))
    train=json.loads((self.d/'training').read_bytes());train['repair']=PERFORMANCE_REPAIR
    if case=='nonzero_optimizer':train['optimizer_steps']=1
    save('training',enc(train))
    stages=[]
    for stage in ['replay','baseline','candidate','baseline_safety','safety','baseline_diagnosis','diagnosis']:
        raw=(stage+' synthetic stage').encode();(self.d/(stage+'.log')).write_bytes(raw);stages.append(dict(stage=stage,reason='exit',exit=0,log_sha256=H(raw)))
    if case=='failed_stage':stages[1]['exit']=124;stages[1]['reason']='timeout'
    save('stages',enc(stages))
    old=rows(self.d/'baseline');(self.d/'historical.tapes').mkdir();rep=[]
    for i,r in enumerate(old):
        r['source']=dict(source,commit=HISTORICAL_COMMIT)
        g,seat=r['map_sha256'],r['seat']
        if i==0 and case!='erase_history_failure':
            r.update(outcome='invalid',invalid={'reason':'TimeoutError','tick':224},peak_ms=[119.64,6.]);continue
        acts=[{},{}];acts[seat]={'fire':True};tape=enc([[60,acts],[64,acts]])
        (self.d/'historical.tapes'/(g+'-'+str(seat)+'.json')).write_bytes(tape)
        r.update(calls=[2,2],tape_file_sha256=H(tape),trace_sha256=H((json.dumps(acts,separators=(',',':'),sort_keys=True).encode()+b'\n')*2))
        for tick in (60,64):
            rep.append(dict(map=g,seat=seat,tick=tick,identical=True,encoded_equal=True,prior_equal=True,recorded_action=acts[seat],uncached_action=acts[seat],cached_action=acts[seat],uncached_ms=10.,cached_ms=11. if case=='slower' else 5.,short_hits=1,long_hits=1,cold_first_decision=tick==60))
    raw=lines(old);save('historical_baseline',raw,'historical')
    (self.d/'replay').mkdir()
    if case=='replay_action':rep[0]['cached_action']={}
    if case=='replay_missing':rep.pop()
    dr=lines(rep);(self.d/'replay'/'decisions.jsonl').write_bytes(dr)
    report=dict(schema='katatank-cache-performance-v1',source=source,baseline_sha256=H(raw),checkpoint_sha256=model,compile_ms=1.,model_load_ms=2.,valid_games=15,decisions=30,mismatch_count=0,mismatches=[],short_hits=len(rep),long_hits=len(rep),decisions_sha256=H(dr))
    for n,k,cold in [('uncached','uncached_ms',False),('cached','cached_ms',False),('uncached_without_first_per_game','uncached_ms',True),('cached_without_first_per_game','cached_ms',True)]:
        report[n]=distribution([r[k] for r in rep if not cold or not r['cold_first_decision']])
    if case=='replay_timing_fake':report['cached']['p95_ms']=.1
    save('replay',enc(report),'replay/report.json')
    if case=='missing_off_funnel':m['files'].pop('baseline_funnel')
    atomic(self.p,m)
    return m,H(raw)
 def checked(self,case='pass'):
    m,h=self.performance_fixture(case)
    with patch('katatank.duel_performance_verify.HISTORICAL_SHA',h),patch('katatank.duel_performance_verify.HISTORICAL_DECISIONS',30):
        return derive(m,self.d)
 def test_positive_only_performance_can_promote(self):
    issues,_,complete=self.checked()
    self.assertTrue(complete,issues);self.assertEqual(issues['PERFORMANCE']['state'],'verified')
    self.assertEqual(len(issues['PERFORMANCE']['historical_failures']),1)
    for k,r in issues.items():
        if k not in ('EVIDENCE','PERFORMANCE'):self.assertNotEqual(r['state'],'verified',k)
 def test_wrong_flag(self):self.assertFalse(self.checked('wrong_cache_flag')[2])
 def test_wrong_tape_policy_digest(self):self.assertFalse(self.checked('wrong_tape_bind')[2])
 def test_off_diagnostic_action(self):self.assertFalse(self.checked('off_diagnosis_action')[2])
 def test_trace_cache_flag(self):self.assertFalse(self.checked('trace_cache_flag')[2])
 def test_source_mismatch(self):self.assertFalse(self.checked('arm_source')[2])
 def test_no_nonzero_weight_update(self):self.assertFalse(self.checked('nonzero_optimizer')[2])
 def test_erase_history_failure(self):self.assertFalse(self.checked('erase_history_failure')[2])
 def test_replay_actions_not_only_claim_bit(self):self.assertFalse(self.checked('replay_action')[2])
 def test_replay_missing_action(self):self.assertFalse(self.checked('replay_missing')[2])
 def test_replay_fake_timing(self):self.assertFalse(self.checked('replay_timing_fake')[2])
 def test_missing_off_diagnosis(self):self.assertFalse(self.checked('missing_off_funnel')[2])
 def test_stage_failure_cannot_close(self):
    issues,_,complete=self.checked('failed_stage');self.assertFalse(complete);self.assertNotEqual(issues['PERFORMANCE']['state'],'verified')
 def test_fresh_timeout_keeps_open(self):
    issues,_,complete=self.checked('fresh_timeout');self.assertTrue(complete);self.assertEqual(issues['PERFORMANCE']['state'],'open')
 def test_exact_but_slower_keeps_open(self):
    issues,_,complete=self.checked('slower');self.assertTrue(complete);self.assertEqual(issues['PERFORMANCE']['state'],'open')
 def test_recipe_explicit_two_arms_and_no_optimizer(self):
    self.fixture('timeout');finalize(self.s,self.p)
    rp=self.d/'perf.json';base=self.d/'base.ckpt';base.write_bytes(b'fixture');atomic(self.d/'origin.json',dict(candidate_sha256=H(base.read_bytes())))
    r=dict(round_id='perf',repair=PERFORMANCE_REPAIR,issue='PERFORMANCE',scope='test-only',map_start=0,map_count=8,baseline_checkpoint='base.ckpt',baseline_log='baseline',weight_origin='origin.json',dev_maps='candidate',opponent='training',ci='ci')
    atomic(rp,r)
    with patch('katatank.duel_cycle.HISTORICAL_SHA',H((self.d/'baseline').read_bytes())),patch('katatank.duel_cycle.subprocess.run',return_value=type('R',(),{'returncode':0})()) as calls:
        receipt=execute(rp,self.s)
    self.assertFalse(receipt['complete'])
    commands=[x.args[0] for x in calls.call_args_list]
    self.assertEqual([x[2] for x in commands],['katatank.duel_cache_replay','katatank.duel_public_guide','katatank.duel_public_guide','katatank.duel_safety_gate','katatank.duel_safety_gate','katatank.duel_hybrid_funnel','katatank.duel_hybrid_funnel'])
    self.assertIn('--require-speed',commands[0])
    for idx,mode in [(1,'off'),(2,'on'),(5,'off'),(6,'on')]:self.assertEqual(commands[idx][commands[idx].index('--decision-cache')+1],mode)
    self.assertEqual(json.loads((self.d/'perf/frozen-weight-origin.json').read_bytes())['optimizer_steps'],0)
    self.assertIsNone(meta(self.s).get('lease'))
 def test_actual_parameter_switch_selects_cache_path(self):
    from katatank.duel_decision_cache import run_policy
    o={};c={};guide=Mock();guide.choose.return_value={};model=Mock(return_value=[[1.]]);encode_fn=Mock(return_value='fixture')
    run_policy(o,c,model,guide,encode_fn,'off');self.assertEqual(len(encode_fn.call_args.args),2);self.assertEqual(len(guide.choose.call_args.args),3)
    run_policy(o,c,model,guide,encode_fn,'on');self.assertEqual(len(encode_fn.call_args.args),3);self.assertEqual(len(guide.choose.call_args.args),4)
    self.assertIs(encode_fn.call_args.args[2],guide.choose.call_args.args[3]);self.assertFalse(encode_fn.call_args.args[2].active)
    with self.assertRaises(ValueError):run_policy(o,c,model,guide,encode_fn,'fake')
