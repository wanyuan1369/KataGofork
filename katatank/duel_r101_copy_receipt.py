"""Measured original teacher copy speed, exact scoped research only."""
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r101-exact-copy-timing-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R101ExactCopyTiming' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 a,b,c,d,e,g=map(lambda k:read(f[k]),('base','candidate','regbase','regcandidate','partialbase','partialcandidate'))
 need(a['reg_sha']==h('regbase') and b['reg_sha']==h('regcandidate') and a['partial_sha']==h('partialbase') and b['partial_sha']==h('partialcandidate') and d['base_report_sha']==h('base') and d['base_profile_registration_sha']==h('regbase') and not c['source']['dirty'] and not d['source']['dirty'],'frozen reports')
 need(a['facts']==e['facts'] and b['facts']==g['facts'] and a['roots']==b['roots']==len(a['facts'])==len(b['facts'])==11 and all(x['root']==y['root'] and x['sig']==y['sig'] and x['actual_public']==y['actual_public'] for x,y in zip(a['facts'],b['facts'])),'exact root semantics')
 for q in (a,b):
  for arm,stat in q['actual_perf'].items():
   times=[r[arm]['elapsed_ms'] for v in q['facts'] for r in v['timings']]
   need(len(times)==stat['count']==22 and abs(sum(times)-stat['sum_ms'])<1e-6 and sum(t>100 for t in times)==stat['over100']==22,'actual measured wall time')
 speed=b['actual_perf']['reference']['sum_ms']/b['actual_perf']['both']['sum_ms'];need(1.10<speed<1.12,'actual measured copy effect')
 return dict(schema='katatank-r101-exact-copy-timing-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(roots=11,repeated_reference_pairs=22,base=a['actual_perf'],copy=b['actual_perf'],copy_actual_speedup=speed,all_copy_over100=44,exact_signature=True,source=d['source'],origin=dict(baby_role='not_present',baby_action_labels=False,weight_updates=0)),scope='Original own teacher roots only, exact signatures and measured single-process primitive internal observation copy. cProfile times are overlapping diagnostic times, not wall-clock speedup. Default old deepcopy retained, optional offline only; no arbitrary object generalization or deployment claim.',may_promote=False,open=[dict(id='STEADY_COMBAT_DEADLINE',diagnosis='Actual 22 paired root times combined copy7.818→7.038s (1.111x) all>100ms. Original profiling reveals overhead but actual wall clock improvement far smaller. No deployment pass.',acceptance='Keep optional scoped known-primitive research only, continue actual root latency profiling and retained original search semantics before strict 100ms full ordinary evaluation.')])
