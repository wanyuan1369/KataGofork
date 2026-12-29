"""Actual complete independent technical preregistration and fixed stage0 approval, no full course result."""
import collections,gzip,json,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r203-course-stage-prereg-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R203CourseStagePreregistration' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r,a,detail,g,old,trans,st,fi,approval,gate=(read(f[k])for k in ('reg','authorization','gate_detail','geometry','old_fixture_audit','transport_audit','stage_audit','fixture','stage0_approval','gate'))
 need(g['pass_'] is True and g['geometry_collisions']==0 and g['registered_games']==48 and g['paired_control_guide']==24 and g['unique_source_scenarios']==6 and g['maps_sha']==r['maps_sha']==h('maps') and g['gate_sha']==r['gate_sha']==h('gate')==detail['gate_numeric_sha'] and r['map_registration_sha']==st['map_registration_sha']==h('map_reg'),'independent actual six novel course geometries and fixed paired roster (not held)')
 need(r['source']==fi['source'] and r['source']['script_sha']==st['source_sha']==h('source') and r['fixture_sha']==st['fixture_sha']==h('fixture') and st['registration_sha']==a['registration_sha']==approval['registration_sha']==h('reg') and st['previous_transport_report_sha']==h('transport_audit') and trans['geometry_report_sha']==st['geometry_report_sha']==h('geometry') and trans['old_fixture_independent_sha']==h('old_fixture_audit') and trans['approved_generator'] is True and old['approved_generator'] is True and st['approved_generator'] is True and st['actual_library_verified']is False,'exact independent source/gzip/entry stage scope, no false actual stage claim')
 need(st['stage_fixture_sha']==h('stage_fixture') and st['stage_compare_sha']==h('stage_compare') and st['diff_sha']==h('stage_diff') and len(st['gate_negatives'])==11 and len(st['archive_negatives'])==4 and old['owned_rows']==32 and old['joint_visits']==224 and old['children']==120 and old['beam_edges']==440,'actual old physical replay and real transport-stage controls')
 need(a['approved'] is True and a['generation']==0 and a['scope']=='R203-all48' and a['independent_sha']==h('stage_audit') and a['gate_detail_sha']==h('gate_detail') and a['gate_sha']==h('gate') and r['initial_parent']['sha']==a['producer']['sha']==h('producer') and a['producer']['identity']==fi['producer'] and fi['producer']['producer_kind']=='swa' and fi['producer']['swa_n']==7 and a['producer']['fp']==fi['producer']['model_fp'],'exact true P1 SWA, approved immutable full-course/detailed gates, not P2')
 s=r['schedule'];need(s['cheap_prob']==.75 and s['cheap_visits']==2 and s['full_visits']==12 and s['depth']==1 and s['guide_mix']==.2 and s['guide_only']=='full battle' and s['guide_width']==2 and s['guide_depth']==12 and s['guide_cap']==690 and s['area']==361 and s['cheap_weight']==0 and s['full_weight']==1 and r['transport']['codec']=='gzip' and r['transport']['roundtrip'] is True,'frozen same original cap and guide-only prior treatment')
 keys=r['keys'];stages=r['stages'];need(len(keys)==st['registered_games']==48 and len(stages)==6 and stages==st['stages'] and len({x['key']for x in keys})==48 and approval['approved'] is True and approval['stage']==0 and approval['authorization_sha']==h('authorization') and approval['roster']==stages[0] and approval['previous_archive_receipt_sha']is None,'actual stage0 external authorization only, no subsequent or full game claim')
 pairs=collections.defaultdict(list);allkeys=[]
 for k in keys:pairs[(k['index'],k['hero'],k['opponent'])].append(k)
 need(len(pairs)==24,'all same scenario matched control/guide')
 for a0 in pairs.values():
  need(len(a0)==2 and {x['mode']for x in a0}=={'control','guide'} and all(a0[0][t]==a0[1][t]for t in ('index','hero','opponent','map_sha','seed','cap_seed','behavior_seeds','prior_seed_base')),'exact fixed map/seat/opponent and common Rand pairing')
 for j,t in enumerate(stages):
  kk=[x['key']for x in keys if x['index']==j]
  need(t['index']==j and t['keys']==kk and len(kk)==8 and len(t['parts'])==4 and all(len(p)==2 for p in t['parts']) and set(sum(t['parts'],[]))==set(kk),'fixed map-by-map 6×8 and four two-key workers')
  allkeys+=kk
 need(allkeys==[x['key']for x in keys],'all 48 once')
 B=collections.Counter()
 with zipfile.ZipFile(f['prereg_archive'])as z:
  base='r203-course-batched/'
  for k,t in [('generate.py','source'),('registration.json','reg'),('maps.json','maps'),('map-registration.json','map_reg'),('fixture/report.json','fixture'),('stage-fixture.json','stage_fixture'),('schedule-only.diff','stage_diff')]:
   need(H(z.read(base+k))==h(t),'archived exact prereg '+k)
  cases=fi['cases'];d={x['key']:x for x in st['records']}
  need(len(cases)==len(d)==st['actual_microfixture_count']==32,'all final 32 exact true microfixture keys')
  for c in cases:
   k=c['key']['key'];p=base+'fixture/'+k;gz=z.read(p+'.json.gz');side=json.loads(z.read(p+'.json.gz.sha256.json'));b=gzip.decompress(gz);q=json.loads(b);npz=z.read(p+'.npz');t=d[k]
   need(side==c['trace_transport']==t['transport'] and side['codec']=='gzip' and H(gz)==side['compressed_sha']==c['trace_sha'] and H(b)==side['raw_sha'] and len(gz)==side['compressed_bytes'] and len(b)==side['raw_bytes'] and H(npz)==c['row_sha']==t['npz_sha'],'real original and compressed double SHA/length plus actual NPZ')
   cfg=q['config'];budget=2 if cfg['cheap']else 12;need(c['visits']==sum(v for _,v in q['joint'])==budget and q['real_seats']==[c['key']['hero']],'actual true own-seat root visits, no copied opponent P')
   fullbattle=not cfg['cheap'] and q['tick']>=60;G=q['root_prior'].get('guide');B.update(cases=1,visits=budget,raw=len(b),compressed=len(gz),search_over100=int(q['search_ms']>100))
   if fullbattle:
    need(c['multi']>1 and G and G['mode']==c['key']['mode'] and G['seat']==c['key']['hero'] and G['mix']==(.2 if c['key']['mode']=='guide' else 0.) and len(G['pre'])==len(G['applied'])==97 and all(abs(G['applied'][x]-(1-G['mix'])*G['pre'][x]-G['mix']*int(x==G['hint']))<1e-7 for x in range(97)),'true full battle soft prior only, genuine multiple explored alternatives')
    B['full_battle']+=1
   else:need(G is None and q['guide_ms']==0.,'cheap/prep identity no guide')
 need(B['cases']==32 and B['full_battle']==8 and B['visits']==224 and B['raw']==st['raw_bytes'] and B['compressed']==st['gzip_bytes'],'actual final fixture counts and storage bytes')
 need(gate==dict(net_extra_clean_active=4,layouts=3,strong_extra_clean_active=1,positive_clean_fire_rows=32,positive_games=4,strict_preinjury_hits=8,own_reflection_injury=0,selected_unique_clean_fire_rows=16,selected_games=4,selected_strong_rows=4,selected_true_hit_roots=4),'no edited admission threshold after results')
 return dict(schema='katatank-r203-course-stage-prereview-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(registered=48,stages=6,fixed_per_stage=8,old_independent_32=dict(visits=old['joint_visits'],beam_edges=old['beam_edges'],child_edges=old['children']),new_transport=dict(B),source=h('source'),gate_sha=h('gate'),gate_detail_sha=h('gate_detail'),technical_review_sha=h('stage_audit'),external_course_authorization_sha=h('authorization'),stage0_authorization_sha=h('stage0_approval'),actual_full_games_in_prereg=0),scope='Actual independent de-duplicated six new training-course geometries/48 exact matched keys. True original32 single-root fixture and cold original C/public NN/Rand/marginals/PVT/guide prior verified, gzip transport dual SHA and AST staging-only plus real negative controls. Final technical source approval and exact external stage0 only; no actual natural course in prereg, synthetic Library gate not real upload. Six batches each eight complete, actual Library retrieve hash/member/CRC and independent original C gate before next. No policy change from transport, no Baby/held/official.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='Actual independent technical guide/control source and true fixtures registered after verified sparse attack/value findings, no full new course outcome yet.',acceptance='Execute all six fixed batches only sequential actual archive+retrieval and independent per-stage verification. All48 must finish and pass predeclared actual net clean-active across layouts/strong, real positive fire/strict-preinjury hit and zero own reflected injury gates; writer selected genuine guide clean-fire coverage before any training. Stop failed/unstarted explicitly without adjusting thresholds or copying opponent.')])
