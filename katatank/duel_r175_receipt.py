"""Post-R158 measured timing equivalence, retained motion failures and response-scope audit."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r175-exact-diagnostics-and-response-scope-v1'
def jl(p):
 with p.open() as stream:return [json.loads(l) for l in stream if l.strip()]
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R175ExactDiagnosticsAndResponseScope' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 a=read(f['mask_report']);b=read(f['cache_report']);mr=read(f['mask_reg']);br=read(f['cache_reg']);orig=read(f['original_summary']);ind=read(f['original_independent']);m0=read(f['mask_small']);mp=read(f['mask_positive']);cache=read(f['cache_small']);behavior=read(f['behavior']);positions=jl(f['positions'])
 need(a['registration_sha']==h('mask_reg') and b['registration_sha']==h('cache_reg') and mr['r158_summary_sha']==br['summary_sha']==behavior['summary_sha']==h('original_summary') and br['r168_report_sha']==h('cache_small') and behavior['positions_sha']==h('positions'),'exact previous archived complete source and incremental reports')
 need(mr['mask_source_sha']==h('mask_code') and br['r168_source_sha']==h('cache_code') and m0['battle_pairs']==42 and len(mp['facts'])==2 and [len(x['legacy_positive_fire']) for x in mp['facts']]==[6,3] and len(cache['facts'])==28 and cache['mutation_rebuild']==['wall','rule','center','configuration'] and b['returned_copy_no_poison'],'positive local proof controls and exact optimized source')
 keys={f'{i}-{s}-{arm}' for i in range(4) for s in (0,1) for arm in ('parent','pvt','value-only')}
 A={x['key']:x for x in a['results']};B={x['key']:x for x in b['results']};O={f"{x['index']}-{x['seat']}-{x['arm']}":x for x in orig['records']};I={f"{x['index']}-{x['seat']}-{x['arm']}":x for x in ind['results']}
 need(len(A)==len(B)==len(O)==len(I)==24 and set(A)==set(B)==set(O)==set(I)==keys and a['completed_roots']==len(positions)==7120,'all 24 previously completed games, no newly applied action')
 P=collections.defaultdict(list)
 for p in positions:P[f"{p['index']}-{p['seat']}-{p['arm']}"].append(p)
 T=collections.Counter();per=collections.defaultdict(collections.Counter);mt=collections.Counter()
 for k in sorted(keys):
  x=A[k];y=B[k];o=I[k];d=f['original_summary'].parent/'matches'/k;old=read(d/'funnel.json');tape=read(d/'tape.json');ma=f['mask_reg'].parent/(k+'-roots.jsonl');ca=f['cache_reg'].parent/(k+'-roots.jsonl');need(x['roots_file_sha']==H(ma.read_bytes()) and y['evidence_sha']==H(ca.read_bytes()) and x['terminal_sha']==y['terminal_sha']==o['terminal_sha'] and not x['mismatches'] and not x['exceptions'] and not y['mismatches'] and not y['exceptions'],'replay hashes and terminal state')
  p=jl(ma);q=jl(ca);need(len(p)==len(q)==len(old)==len(tape)==len(P[k])==x['roots']==y['roots']==o['n_decisions'],'complete all recorded roots')
  seat=int(k.split('-')[1]);arm=k.split('-',2)[2];G=collections.Counter();M=collections.Counter()
  for j,(u,v,w,t,r) in enumerate(zip(p,q,old,tape,P[k])):
   mask=H(bytes(w['opponent_legacy_mask']));leg=H(bytes(w['legal']))
   need(u['root']==v['root']==j and u['tick']==v['tick']==w['tick']==r['tick']==t[0] and u['before_sha']==v['before_sha']==w['before_sha'] and u['after_sha']==v['after_sha']==w['after_sha'] and u['mask_sha']==u['expected_mask_sha']==mask and u['command']==u['expected_command']==t[1][1-seat] and u['equal_mask'] and u['equal_raw'] and u['equal_used_raw'] and u['exception'] is None,'old mask/command exact at actual native state')
   need(v['exact'] and v['old_sha']==v['new_sha'] and len(v['old_sha'])==5 and v['archive_legal_same'] and v['archive_legal_sha']==v['old_sha'][2]['sha']==leg==r['legal_mask_sha'] and v['old_error'] is None and v['new_error'] is None and v['cache_hit']+v['cache_miss']==1,'all five exact cache outputs and archive mask')
   need(r['action']==w['action'] and str(r['action']) in behavior['action_dict'] and all(math.isfinite(n) and n>=0 for n in (u['warm_response_ms'],u['old_game_recorded_ms'],v['old_ms'],v['new_ms'])),'unchanged original chosen action and real recorded clocks')
   G.update(roots=1,clock_pairs=1,hits=v['cache_hit'],misses=v['cache_miss'],old_ms=v['old_ms'],new_ms=v['new_ms'],old_over100=v['old_ms']>100,new_over100=v['new_ms']>100)
   M.update(warm_response_ms=u['warm_response_ms'],warm_over100=u['warm_response_ms']>100,old_recorded_ms=u['old_game_recorded_ms'],old_recorded_over100=u['old_game_recorded_ms']>100)
   if r['tick']>=60:
    c=behavior['action_dict'][str(r['action'])];need(c['turn']>0 and not c['fire'],'actual all one turn direction, zero fire');per[arm][str(r['action'])]+=1
  for u,v in G.items():need(math.isclose(v,y[u],abs_tol=1e-6),'cache clock/count aggregation')
  for u,v in M.items():need(math.isclose(v,x[u],abs_tol=1e-6),'mask clock/count aggregation')
  T.update(G);mt.update(M)
 need(T['roots']==7120 and T['hits']==7104 and T['misses']==16 and T['old_over100']==T['new_over100']==1 and all(math.isclose(v,b['totals'][k],abs_tol=1e-6) for k,v in T.items()) and mt['warm_over100']==62 and mt['old_recorded_over100']==79 and all(math.isclose(v,a['totals'][k],abs_tol=1e-6) for k,v in mt.items()),'actual aggregate timing pairs')
 need(sum(sum(p.values()) for p in per.values())==6760 and all(dict(v)==behavior['stats'][k]['battle_hist'] for k,v in per.items()),'actual all 6760 battle actions, one-sided movement collapse')
 # Recorded finite proof extension: every old distinct root and every plan, including rejects.
 px=read(f['push_summary']);pr=read(f['push_reg']);pc=read(f['push_controls']);C=collections.Counter();Pkeys=set()
 for e in px['evidence']:
  p=f['push_summary'].parent/e['file'];need(H(p.read_bytes())==e['sha'],'actual push proof record');v=read(p);need(v['key'] not in Pkeys and len(v['results'])==45 and not v['positives'],'unique 45 fixed plans');Pkeys.add(v['key']);C.update('prefix' if x is None else str(x[0]) for x in v['results'])
 need(len(px['rows'])==54 and len(Pkeys)==36 and set(x['key'] for x in px['rows'])==Pkeys and len(pr['plans'])==45 and C==px['statuses']=={'-3':1061,'-5':79,'prefix':480} and px['new_positive_plans']==px['new_positive_roots']==0 and pc['sampled_one_frame']==400 and pc['push_controls']==5 and pc['near_wall_events'][0]['owner']==pc['near_wall_events'][0]['victim']==0,'fixed proof-only census, no new natural certified plans, negative control real self event')
 # R165 actual finite search and R173 semantic mismatch.
 z=read(f['pose_audit']);zr=read(f['pose_reg']);s=read(f['response_scope']);sr=read(f['response_reg']);p0=read(f['positive_paths'])
 need(z['registration_sha']==sr['r165_registration_sha']==h('pose_reg') and sr['r165_audit_sha']==h('pose_audit') and sr['script_sha']==h('response_script') and s['registration_sha']==h('response_reg') and len(z['facts'])==45 and len(zr['roots'])==15 and zr['arms']==['distance','r144','pose_route'],'all recorded 15 failed roots and 3 fixed finite search arms')
 F=collections.defaultdict(collections.Counter);Z={}
 for y in z['facts']:
  k=(y['root'],y['arm']);need(k not in Z,'duplicate finite arm');p=f['pose_reg'].parent/(str(k[0])+'-'+k[1])/'report.json';q=read(p);need(y['report_sha']==H(p.read_bytes()) and q['counts']==y['counts'] and q['root']==k[0] and q['arm']==k[1] and y['probe_hits']==y['trade_window_probes']+y['clean_active_probes'] and q['counts'].get('probe_self_hits',0)==0 and all(not v['own_self_hit'] for v in q['probes']),'actual finite probe report binding');Z[k]=y;F[k[1]].update(arms=1,new_safe_window=y['new_safe_window'],trade_window_probes=y['trade_window_probes'],clean_active_probes=y['clean_active_probes']);F[k[1]].update(y['counts'])
 need(len(Z)==45 and all(F[k][j]==v for k,x in z['totals'].items() for j,v in x.items() if j!='safe'),'actual full finite comparison')
 U={x['native']:x for x in s['unique']};need(len(U)==len(s['unique'])==255 and len(s['references'])==len(sr['references'])==356 and all(x['same']==(x['full']==x['old']) and x['old_mask']==[i for i in x['full_mask'] if i<37] for x in U.values()),'same public state actual raw old37/full97 responses')
 affected=set();diff=0;diffu=sum(not v['same'] for v in U.values())
 for a0,v in zip(sr['references'],s['references']):
  u=U[v['native']];need(all(v[k]==x for k,x in a0.items()) and v['same']==u['same'] and v['expected_full']==u['full'] and v['public_sha']==u['op_public_sha'] and v['report_sha']==Z[v['key'],v['arm']]['report_sha'],'full fixed parent and probe reference provenance')
  if not v['same']:affected.add(v['key']);diff+=1
 need(diff==s['different_refs']==135 and diffu==s['different_unique']==98 and sorted(affected)==s['affected_keys']==[2,4,5,6,7,8,9,10,11,12,13,14,15],'real semantic mismatch, not transfer evidence')
 paths=collections.defaultdict(list)
 for a0 in p0:
  k=(a0['key'],a0['arm']);p=a0['window_path'];refs={tuple(x['path']) for x in s['references'] if (x['key'],x['arm'])==k and not x['same'] and tuple(x['path'])==tuple(p[:len(x['path'])])}
  need(refs=={tuple(x) for x in a0['differing_response_prefixes']},'positive path mismatch actually present');paths[k[0]].append(bool(refs))
 need(len(p0)==13 and all(not x for x in paths[1]) and set(paths)=={1,5,6,14,15} and all(all(v) for k,v in paths.items() if k!=1),'only existing exchange window transfers uncontradicted by response census; all new-window paths require rerun')
 return dict(schema='katatank-r175-exact-diagnostics-and-response-scope-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(archive_roots=7120,actual_battle_actions=6760,battle_action_hist={k:dict(v) for k,v in per.items()},mask_clock=dict(mt),cache_clock=dict(T),push_status=dict(C),new_push_certificates=0,finite_arms={k:dict(v) for k,v in F.items()},response_distinct=255,response_different=98,response_references=356,response_different_references=135,affected_keys=sorted(affected),uncontradicted_existing_window_keys=[1]),scope='Frozen archive R158 complete 24 original C routes, exact all public recorded old37 response and optional own static encoder equivalence, actual clocks in diagnostic contexts only. Old raw archive vs new response timings are not a controlled simultaneous speedup; static A/B clocks are controlled. Movement collapse independently reproduced. R162 conservative bounded proof census adds zero real windows. R165 finite physical diagnoses use full97 raw mask, not intended old37. R173 full 356-reference 255-state scope exposes 98 true command mismatches; existing exchange key1 uncontradicted, all new window paths need old37 replay; no new complete natural game or competitive win.',may_promote=False,open=[
 dict(id='FIRST_COMBAT_DEADLINE',diagnosis='Exact old37-mask-only raw response and own static cache separately preserve all7120 archived decisions; masks/commands/full5 features unchanged. Raw archive cross-environment62 vs79 >100, controlled encoder A/B1 vs1 >100, cold build remains. No new competitive timings.',acceptance='Only opt-in combined exact frozen evaluator; use new fixed ordinary all-key full natural runs, retain every timeout, independent C replay and actual first/step clocks, no retroactive reclassification.'),
 dict(id='STATE_CONDITIONED_POLICY_FEATURES',diagnosis='All6760 R158 battle decisions have positive turn and no fire across three frozen models. R165 new pose-route reaches fewer windows and fewer clean probes than distance. R173 proves old37/full97 actual response mismatch on98/255 distinct states incl all new window paths.',acceptance='Repeat all fixed15×3 finite motion roots with native original R160 old37 response, only actual matched public state commands count. Complete true paired natural continuations from positive transfer paths, followed by separately frozen real own training and independently held ordinary evaluation; no claim based on bounded movement alone.')
 ])
