"""Actual historical slow/control call CPU profile, with high probe-overhead caveat."""
import collections,math,statistics,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r175_receipt import jl
SCHEMA='katatank-r180-actual-historical-call-resource-profile-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R180ActualHistoricalCallResourceProfile' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg=read(f['registration']);r=read(f['receipt']);g=read(f['aggregate']);co=read(f['coarse_registration']);cr=read(f['coarse_receipt']);cs=read(f['coarse_summary']);ind=read(f['independent']);z=read(f['r174_summary']);a=read(f['r174_independent'])
 need(reg['source']==r['source']==co['source']==cr['source'] and reg['script_sha']==h('script') and co['script_sha']==h('coarse_script') and reg['freeze_sha']==co['freeze_sha']==h('freeze') and reg['authorization_sha']==co['authorization_sha']==h('authorization') and reg['maps_sha']==co['maps_sha']==h('maps') and r['registration_sha']==g['registration_sha']==ind['registration_sha']==h('registration') and r['calls_sha']==g['calls_sha']==ind['calls_sha']==h('calls') and cr['registration_sha']==ind['coarse_registration_sha']==h('coarse_registration') and cr['calls_sha']==ind['coarse_calls_sha']==h('coarse_calls') and ind['r174_independent_sha']==h('r174_independent') and reg['matches']==co['matches'] and len(reg['matches'])==48 and r['calls']==g['actual_calls']==315 and cr['calls']==15 and g['complete'],'exact historical output diagnosis source and complete actual independent matched registration')
 E={};orig={};T=collections.Counter();f0=f['r174_summary'].parent
 for x in z['records']:
  k=(x['index'],x['seat'],x['arm']);d=f0/'matches'/f'{k[0]}-{k[1]}-{k[2]}';q=read(d/'funnel.json');t=read(d/'tape.json');need(H((d/'funnel.json').read_bytes())==x['funnel_sha'] and H((d/'tape.json').read_bytes())==x['tape_sha'] and H((d/'result.json').read_bytes())==x['result_sha'] and len(q)==len(t)==x['roots'],'all independent original complete tapes remain exact')
  prior=[None,None]
  for j,(u,v) in enumerate(zip(q,t)):
   T['roots']+=1
   for s in (0,1):
    key=(k,j,s);orig[key]=(u,v);ms=u['ms'][s];role='own' if s==k[1] else 'enemy'
    if ms>100:
     need(prior[s] is not None,'missing prior control');p=prior[s];E[key]=dict(key=list(k),subject=s,role=role,row=j,tick=u['tick'],original_ms=ms,control_row=p,control_tick=q[p]['tick'],control_ms=q[p]['ms'][s]);T[role]+=1
    else:prior[s]=j
 need(T=={'roots':14704,'own':98,'enemy':86} and len(E)==len(reg['references'])==184 and set(E)=={(tuple(v['key']),v['row'],v['subject']) for v in reg['references']} and all(v==E[tuple(v['key']),v['row'],v['subject']] for v in reg['references']),'actual original184 timeouts and exact nearest prior same-seat control')
 def expected(refs):
  out=collections.defaultdict(set)
  for v in refs:
   k=tuple(v['key']);s=v['subject'];out[k,v['row'],s].add('timeout');out[k,v['control_row'],s].add('control')
  return out
 def verify_calls(inpath,refs,N):
  expected0=expected(refs);rows=jl(inpath);out=collections.defaultdict(list);seen=set()
  for x in rows:
   k=tuple(x['key']);key=(k,x['row'],x['seat']);need(key in expected0 and key not in seen and set(x['labels'])==expected0[key],'actual fixed calls no duplicate or unavailable control');seen.add(key);u,t=orig[key]
   need(x['tick']==u['tick'] and x['orig_ms']==u['ms'][x['seat']] and x['public_sha']==u['public_sha_by_seat'][x['seat']] and x['action']==t[1][x['seat']] and x['role']==('own' if x['seat']==k[1] else 'enemy') and all(math.isfinite(x[n]) and x[n]>=0 for n in ('baseline_wall_ms','baseline_thread_ms')),'actual archived action/public digest and real new times')
   for label in x['labels']:out[x['role']+'-'+label].append(x)
  need(len(rows)==len(expected0)==len(seen)==N,'actual matched call scope')
  return out
 full=verify_calls(f['calls'],reg['references'],315);sub=verify_calls(f['coarse_calls'],co['references'],15);need({k:len(v) for k,v in full.items()}=={'own-timeout':98,'own-control':62,'enemy-timeout':86,'enemy-control':69} and len(co['references'])==8 and all(v==E[tuple(v['key']),v['row'],v['subject']] for v in co['references']),'all full315 and fixed actual small subset')
 allbytes=f['calls'].read_bytes()
 with zipfile.ZipFile(f['prefix69']) as zp:raw=zp.read('r180-profile/calls.jsonl')
 with zipfile.ZipFile(f['prefix161']) as zp:raw2=zp.read('r180-profile/calls-first161.jsonl')
 need(allbytes.startswith(raw2) and raw2.startswith(raw) and len(raw.splitlines())==69 and len(raw2.splitlines())==161 and ind['prefix69_161_exact'],'actual uninterrupted bytes kept across recovery; no duplicated counts')
 F={}
 for key,rows in full.items():
  d0=ind['full_groups'][key];M=lambda name:statistics.median(x[name] for x in rows);q=dict(n=len(rows),baseline_wall_median=M('baseline_wall_ms'),baseline_thread_median=M('baseline_thread_ms'),baseline_wall_gt100=sum(x['baseline_wall_ms']>100 for x in rows),baseline_thread_gt100=sum(x['baseline_thread_ms']>100 for x in rows))
  need(all(math.isclose(v,d0[k],abs_tol=1e-9) for k,v in q.items()),'actual independent new timing not original adjudication')
  F[key]=dict(q,probe_overhead=d0['overhead_ratio'])
 need(ind['root_count']==T['roots'] and ind['timeout_count']==T['own']+T['enemy'] and ind['own_timeout']==T['own'] and ind['enemy_timeout']==T['enemy'] and ind['unique_calls']==315 and ind['coarse_calls']==15 and not ind['no_prior_control'],'complete independent fixed sample and baseline clock proof')
 Q={}
 for key,rows in sub.items():
  S=collections.defaultdict(list)
  for x in rows:
   for n,v in x['profiles']['coarse']['stages'].items():need(v['calls']>=0 and math.isfinite(v['cpu_ms']) and v['cpu_ms']>=0,'actual top-level stage clock and call count');S[n].append(v['cpu_ms'])
  S={k:dict(min=min(v),median=statistics.median(v),max=max(v),present=len(v)) for k,v in S.items()}
  need(len(rows)==ind['coarse_groups'][key]['n']==cs['groups'][key]['n'] and all(v==ind['coarse_groups'][key]['stages'][k]==cs['groups'][key]['stages'][k] for k,v in S.items()),'real low-overhead stage aggregate; overlapping stages not additive')
  Q[key]=S
 need(Q['own-timeout']['short_test']['present']==4 and Q['enemy-timeout']['raw_candidate_loop']['present']==4 and Q['own-timeout']['short_test']['min']>21 and Q['own-timeout']['short_test']['max']>64 and Q['own-timeout']['nn_forward']['max']<5 and Q['enemy-timeout']['raw_candidate_loop']['min']>37 and Q['enemy-timeout']['raw_candidate_loop']['max']>84,'actual top-level hotspot prioritization not recursive instrumentation artifact')
 y=ind['unexplained_control'];need(y in jl(f['coarse_calls']) and y['baseline_thread_ms']<30 and y['profiles']['coarse']['actual_thread_ms']>130 and y['profiles']['coarse']['stages']['short_test']['cpu_ms']<25,'keep actual unexplained residual, not all timeout causally assigned')
 return dict(schema='katatank-r180-actual-historical-call-profile-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(original_roots=14704,original_timeouts=184,unique_calls=315,coarse_calls=15,actual_groups=F,actual_coarse_stages=Q,unexplained_control=y,interruption_prefix_retained=[69,161]),scope='All R174 original 184 timeout calls and deterministic nearest preceding same-game/seat non-timeout controls dedup315, original exact public SHA and action bindings independently checked; old complete traces already independent original C. New read-only re-call uninstrumented and cProfile clocks only; recursive probe median overhead 2.63–9.17x, do not interpret profiled cumulative percentage as true cost. Fifteen fixed top-level low-overhead slow/control calls independently recomputed; stages overlap; severe residual on one control retained. Producer code asserts full output equality during profiling, logs retain action and public SHA, not full repeated arrays for independent re-forward, so explicit full raw/mask/feature proof is required for new optimization. New host/CPU times cannot revise old validity, no new games.',may_promote=False,open=[dict(id='FIRST_COMBAT_DEADLINE',diagnosis='Actual uninstrumented replay on fixed original slow/control calls and low-overhead stage clocks find own short certificate45-test aggregate21–65ms vs actual NN3–4ms; enemy finite candidate loop38–85ms plus mask8–34ms. Different host allows many old calls under100, some actual CPU slow; one control residual unexplained. Existing decisions and old timeout judgments unchanged.',acceptance='Separate exact single-variable optimizations for own V3 certificate and own raw opponent finite candidate loop. Preserve every original check, legality, arithmetic/iteration order and complete proof; store both raw result objects, five arrays and actual logits, independent boundary fixtures/hidden twins. Compare full315 fixed historical calls and then every14704 original public root, AB/BA actual CPU/wall/cold; reject any difference, no revised historical wins or deadline guarantee.')])
