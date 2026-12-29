"""Actual four-arm historical composition and first-release reach rejection evidence."""
import collections,json,math,statistics,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r175_receipt import jl
SCHEMA='katatank-r187-r188-historical-composition-and-geometric-reasons-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R187R188ActualCompositionAndReachReasons' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r,s,v,i=(read(f[k]) for k in ('compose_reg','compose_summary','compose_receipt','compose_independent'))
 need(r['source']==s['source']==v['source']==i['source'] and not r['source']['dirty'] and s['registration_sha']==v['registration_sha']==i['reg_sha']==h('compose_reg') and s['receipt_sha']==h('compose_receipt') and i['summary_sha']==h('compose_summary') and v['roots_sha']==i['roots_sha']==h('compose_rows') and i['fixture_sha']==v['fixtures_sha']==h('fixtures') and i['archive_sha']==h('compose_archive') and v['exact'] and r['roots']==v['roots']==315,'exact compositional registration and independent original C')
 need(r['modes']==['old','own','enemy','both'] and s['counts']==dict(rows=315,roles={'enemy':155,'own':160},modes=4,weights=3,fixtures_183=15,actual_hidden_twin_pairs=23,additional_boundary=8) and i['fresh_count']==len(i['fresh_indices'])==106 and i['fixture_calls']==69,'four modes, actual three weights and independently recomputed subset')
 q=read(f['fixtures']);need(len(q['r183'])==15 and len(q['r184_twin'])==23 and len(q['r184_boundary'])==8,'actual positive/twin/boundary fixture scope')
 refs=read(f['r180_reg'])['references'];expected={};rows_by_role=collections.defaultdict(list)
 for x in refs:
  for n in ('row','control_row'):expected[tuple(x['key']),x[n],x['subject']]=x['role']
 rows=jl(f['compose_rows']);seen=set();original={};fresh=set(i['fresh_indices'])
 for a in rows:
  key=tuple(a['key']);k='%s-%s-%s'%key
  if k not in original:original[k]=read(f[k+'_orig_funnel'])
  q=original[k][a['row']];kk=(key,a['row'],a['seat'])
  need(kk not in seen and expected[kk]==a['role'] and a['native_sha']==q['before_sha'] and a['public_sha']==q['public_sha_by_seat'][a['seat']],'fixed315 actual old public subject identity and role')
  seen.add(kk);modes=a['all_modes'];need(set(modes)==set(r['modes']) and all(t==modes['old'] for t in modes.values()) and set(modes['old']['models'])=={'parent','hero-v','peer-v'} and len(modes['old']['short'])==97,'complete raw/short/long and all actual model output equal in four arms')
  need(len(a['times'])==2 and all(set(t['order'])==set(r['modes']) for t in a['times']),'two measured orders')
  for t in a['times']:rows_by_role[a['role']].append(t['measure'])
 need(len(rows)==len(seen)==len(expected)==315 and len(original)==40 and len(i['facts'])==48 and sum(x['targets'] for x in i['facts'])==315 and len(fresh)==106,'no original subject loss or duplicate')
 stat={}
 for role,measure in rows_by_role.items():
  group=stat.setdefault(role,{})
  for mode in r['modes']:
   key='own' if role=='own' else 'raw';cpu=[x[mode][key]['cpu_ms'] for x in measure];wall=[x[mode][key]['wall_ms'] for x in measure]
   need(all(math.isfinite(z) and z>=0 for z in cpu+wall),'actual finite clock')
   stats=dict(n=len(cpu),cpu_median=statistics.median(cpu),wall_median=statistics.median(wall),cpu_peak=max(cpu),wall_peak=max(wall),wall_gt100=sum(x>100 for x in wall))
   need(stats==s['stats']['actual_'+role][mode]==i['stats']['actual_'+role][mode],'independent actual timing aggregate')
   group[mode]=stats
 need(stat['own']['old']['wall_gt100']==21 and stat['own']['both']['wall_gt100']==7 and stat['enemy']['old']['wall_gt100']==35 and stat['enemy']['both']['wall_gt100']==16,'actual selected timeouts persist')
 c=read(f['cold']);need(s['cold_sha']==h('cold') and c['source']==r['source'],'real cold process measured separately')
 rr,aa,gg=(read(f[k]) for k in ('reach_reg','reach_audit','reach_reasons'))
 need(rr['source']==aa['source'] and not rr['source']['dirty'] and aa['registration_sha']==h('reach_reg') and rr['independent_sha']==h('first4_independent') and rr['r181_registration_sha']==h('r181_reg') and rr['script_sha']==h('reach_script') and rr['thresholds']==[288,178,112] and rr['budget_per_game_arm']==3000 and len(rr['roots'])==4 and len(aa['facts'])==8,'reach first4 historical independent roots, fixed budget')
 totals=collections.Counter();causes=collections.defaultdict(collections.Counter);unique={};seen=set()
 with zipfile.ZipFile(f['reach_archive']) as z:
  p='r188-threshold/'
  need(H(z.read(p+'registration.json'))==h('reach_reg') and H(z.read(p+'audit.json'))==h('reach_audit') and H(z.read(p+'reason-summary.json'))==h('reach_reasons'),'all8 independently audited raw archive')
  for w in aa['facts']:
   k=w['key'];mode=w['mode'];need((k,mode) not in seen and k in range(4) and mode in ('once','thresholds'),'fixed all eight scopes');seen.add((k,mode));sub=p+f'{k}-{mode}/';rep=json.loads(z.read(sub+'report.json'));need(rep['used']<=3000 and rep['key']==k and rep['mode']==mode and sum(x['used'] for x in w['subgroups'])==rep['used'],'actual edge budget')
   total=collections.Counter()
   for t in w['subgroups']:
    path=sub+f"{t['tick']}-{t['depth']}.jsonl";raw=z.read(path);need(H(raw)==t['trace_sha'],'actual logged per depth branches')
    rec=[json.loads(line) for line in raw.splitlines()];parents=[a for a in rec if a['kind']=='parent'];edges=[a for a in rec if a['kind']=='nonfire'];need(len(parents)==len(t['parents']) and len(edges)==t['used'] and not any(a['kind']=='fire' for a in rec),'raw finite branches, no emitted macro witness')
    for a,b in zip(parents,t['parents']):
     # Original C recheck in the independent audit reproduces the full mask and all45 short calls.
     need(a['path']==b['path'] and a['state']==b['native'] and not a['v3_fire'] and not a['short_fire'] and not b['legal_fire'] and sum(b['short_reasons'].values())==45,'all45 original short first reasons and no legal fire')
     causes[mode].update(b['short_reasons'])
     if b['native'] in unique:need(unique[b['native']]==b['short_reasons'],'same native parent scope stable')
     else:unique[b['native']]=b['short_reasons']
    total.update(parents=len(parents),branches=len(edges),own_injury=sum(a['branch']['own_damaged'] for a in edges),child_self_hit=sum(a['branch']['own_self_hit'] for a in edges),fire_pairs=0,windows=0,short_windows=0,fire_hits=0,fire_clean_hit=0)
   need(dict(total)==w['counts'],'actual independent edge and own-damage count')
   totals.update(total)
 U=collections.Counter()
 for b in unique.values():U.update(b)
 need(dict(totals)==aa['counts']==gg['total'] and dict((k,dict(x)) for k,x in causes.items())==gg['by_arm'] and len(unique)==gg['unique_native_parents']==52 and dict(U)==gg['unique_cause'],'all logged first rejection causes including duplicate parent references')
 need(totals['parents']==216 and totals['branches']==8460 and totals['own_injury']==828 and U=={'short_range_gt112':1485,'release1:enemy_reachable_disk_not_inside_projectile_contact':855} and gg['within112_unique']==19 and gg['unique_long_positive']==0,'actual first rejection not universal impossibility')
 return dict(schema='katatank-r187-r188-actual-composition-and-reach-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(compose_registered=315,compose_four_modes=4,compose_weights=3,compose_independent_fresh=106,compose_independent_fixture_calls=69,actual_clock=stat,reach_actual_parent_references=216,reach_unique_parents=52,reach_actual_edges=8460,reach_actual_own_injury=828,reach_fire_pairs=0,reach_short_first_reasons={k:dict(v) for k,v in causes.items()},reach_unique_first_reasons=dict(U)),scope='R187 all fixed historical315/48, four exact output modes and three weights, independently original C all48 and fresh 106 selected/positive callbacks plus69 fixtures. Original184 adjudications unchanged, no new natural or official resource equivalence. R188 all eight finite scopes of first4 two duplicate track pairs, original C independent path/45 short explains, 216 parent refs and52 unique; first reasons only, not proof all subsequent checks irrelevant or impossible. No new natural, no learner or strength gain.',may_promote=False,open=[dict(id='COURSE_REACH_BEFORE_INJURY',diagnosis='216×45 actual first failures 7020 range and2700 first-release reachable disk not fully covered; 19 unique parents within112 still no shot. More distance crossings alone failed.',acceptance='Separate fixed finite ranking comparison using first-release necessary coverage margin, preserve exact all four release geometry/full V3 and raw opponent; keep actual all edge/candidate/positive/negative. Do not interpret negative margin as sufficient. No natural follow-up unless actual gate and real C hit.')])
