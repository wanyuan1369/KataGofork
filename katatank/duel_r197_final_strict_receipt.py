"""Hash-only, two-independent-review final ordinary cohort accounting.
No coordinates/maps/actions are read by development. Actual score was reconstructed after a frozen display-only defect."""
import collections,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r197-actual-fixed24-strict-ordinary-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R197ActualFixed24StrictOrdinary' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 fr,a,c,p,one,two=(read(f[k])for k in ('freeze','authorization','public_commitment','p1_review','summary','machine'))
 q=read(f['p2_review'])
 need(fr['scope']==a['scope']=='R197-fixed24-own-raw-local-development-v1' and a['approved_to_run'] is a['independent_evaluator_pass'] is True and h('freeze')==a['freeze_sha']==one['freeze_sha']==two['freeze_sha'] and h('authorization')==one['auth_sha']==two['authorization_sha'] and fr['decision_timeout_ms']==100 and fr['startup_timeout_ms']==20000 and fr['serial'] is True and fr['core']==5,'actual frozen independent scope and strict clock')
 need(fr['source']['script_sha']==h('evaluator') and fr['source']['held_public_commitment_sha']==h('public_commitment') and fr['public_commitment']==c and c['count']==4 and c['registered_games']==24 and a['maps_sha']==c['maps_file_commitment'] and len(c['geometry_digests'])==4,'public hash commitment only (no held content)')
 M=fr['models'];need(set(M)=={'P0','P1','P2'} and M['P0']['sha']==h('p0') and M['P0']['producer_kind']=='raw' and M['P0']['producer_fp']==M['P0']['raw'] and M['P0']['swa_n']==0,'exact original P0 raw')
 for n,v in (('P1',p),('P2',q)):
  z=M[n];w=v['actual_checkpoint'];need(a[n.lower()+'_learner_independent_sha']==h(n.lower()+'_review') and v['status'].startswith('PASS_FIXED_G') and z['sha']==h(n.lower())==w['candidate_sha'] and z['producer_kind']=='swa' and z['producer_fp']==w['producer_fp']==w['after']['swa_module'] and z['raw']==w['after']['raw'] and z['swa_container']==w['after']['swa'] and z['optimizer']==w['after']['optimizer'] and z['samples']==w['after']['samples'] and z['swa_n']==w['after']['swa_n']>0,'actual exact reviewed trained SWA, not raw checkpoint')
 need(p['actual_checkpoint']['parent_sha']==M['P0']['sha'] and q['actual_checkpoint']['parent_sha']==M['P1']['sha'],'true frozen lineage')
 need(two['independent_report_sha']==h('second_audit') and one['independent_audit_sha']==h('first_audit') and two['other_mismatches']==0 and one['may_promote'] is False and two['original_aggregate_state']=='empty_failed_original_aggregate' and two['original_aggregate_sha']==h('original_aggregate')==H(b'') and two['original_serial_log_sha']==h('original_serial_log') and two['source_error']['score_call_line']>two['source_error']['loop_end_line'] and two['original_c_sha']=='8aec1f3d28cf2a123e7eed224cb9555178bba1250bb5078435d832e46341f891' and two['original_c_archive_sha']=='3559de0ed936e3ff94bc11a3e3789a4fbd6447ce37cb6c4758c1b32b4cbeaa22','two independently verified original-C reports preserve after-loop original-score defect and failed aggregate')
 keys=fr['keys'];items=two['corrected_keys'];need(len(keys)==len(items)==two['registered_keys']==24 and keys==[x['key']for x in items],'all 24 originally registered fixed execution keys')
 C=collections.defaultdict(collections.Counter);A={};roster={};unique=set();invalid=[];defs=set()
 for t in items:
  k=t['key'];u=(k['index'],k['seat'],k['arm']);i,seat,arm=u;need(u not in unique and i in range(4) and seat in (0,1) and arm in M and t['map_digest'] in c['geometry_digests'] and type(t['game_seed'])is int,'same opaque roster keys')
  unique.add(u);defs.add(t['map_digest']);tag=(t['map_digest'],t['game_seed'])
  if i in roster:need(tag==roster[i],'same map/seed across models and seats')
  roster[i]=tag;v=C[arm];v.update(registered=1)
  for sha in ('result_sha','tape_sha','actual_terminal_hash'):need(len(t[sha])==64 and all(x in '0123456789abcdef'for x in t[sha]),'actual replay artifact hashes')
  need(type(t['actual_tick'])is int and t['actual_tick']>=0 and all(len(t[j])==2 and all(type(x)is int and x>=0 for x in t[j])for j in ('shots','hits','self_hits')) and len(t['peaks_ms'])==2 and all(math.isfinite(x)and x>=0 for x in t['peaks_ms']) and math.isfinite(t['startup_ms']) and t['startup_ms']>=0,'actual finite applied trace facts')
  v.update(all_partial_shots=t['shots'][seat],all_partial_hits=t['hits'][seat],all_partial_self_hits=t['self_hits'][seat])
  v['max_own_ms']=max(v['max_own_ms'],t['peaks_ms'][seat]);v['max_opponent_ms']=max(v['max_opponent_ms'],t['peaks_ms'][1-seat]);v['max_startup_ms']=max(v['max_startup_ms'],t['startup_ms'])
  if t['strict_valid']:
   pts=t['actual_points'];s=t['actual_score'];need(t['actual_terminal'] is True and t['first_invalid'] is None and max(t['peaks_ms'])<=100 and t['startup_ms']<=20000 and pts in ([100.,0.],[0.,100.],[50.,50.]) and s==pts[seat] and sorted(t['original_raw_points'])==[0.,1.] and t['original_raw_score']==t['original_raw_points'][seat],'strict true natural scores, erroneous seat-key serialization separately retained')
   need(not t['active_clean'] or s==100,'strict active only on actual win')
   v.update(valid=1,win=int(s==100),draw=int(s==50),loss=int(s==0),strict_active_clean=int(t['active_clean']),valid_only_shots=t['shots'][seat],valid_only_hits=t['hits'][seat],valid_only_self_hits=t['self_hits'][seat]);A[u]=(s,t['active_clean'])
  else:
   w=t['first_invalid'];need(w and w['reason']=='deadline' and w['ms']>100 and w['applied'] is False and w['tick']==t['actual_tick'] and w['actor'] in (0,1) and w['ms']==t['peaks_ms'][w['actor']] and t['actual_terminal'] is False and t['actual_score'] is t['actual_points'] is t['original_raw_score'] is t['original_raw_points'] is None and not t['active_clean'],'observed exact strict deadline invalid not applied, no score invented')
   v.update(invalid=1);invalid.append(dict(key=k,actor=w['actor'],own=w['actor']==seat,tick=w['tick'],ms=w['ms'],applied=False))
 need(len(defs)==len(roster)==4 and set(roster)==set(range(4)) and len(A)==20 and len(invalid)==4,'complete no replacement actual fixed24')
 for arm,v in C.items():
  j=two['stats'][arm];o=one['stats'][arm];need(j['WDL']==o['WDL']==[v['win'],v['draw'],v['loss']] and all(j[k]==v[k]for k in ('registered','valid','invalid','strict_active_clean','all_partial_shots','all_partial_hits','all_partial_self_hits','valid_only_hits','valid_only_self_hits')) and j['valid_only_windows']==o['valid_fire_windows'] and o['valid_active_clean']==v['strict_active_clean'] and o['valid_shots']==v['valid_only_shots'] and o['valid_hits']==v['valid_only_hits'] and o['valid_self_hits']==v['valid_only_self_hits'] and o['all_prefix_shots']==v['all_partial_shots'] and o['all_prefix_hits']==v['all_partial_hits'] and o['all_prefix_self_hits']==v['all_partial_self_hits'] and all(o[k]==v[k]for k in ('registered','valid','invalid','max_own_ms','max_opponent_ms','max_startup_ms')),'both independent WDL hits windows and timing match exact opaque key values')
  causes=one['win_causes'][arm];need(causes['active_clean_kill']==v['strict_active_clean'] and sum(causes[k]for k in ('active_clean_kill','enemy_self_hit_only','mixed_damage','own_attack_nonclean','referee_tiebreak','referee_tiebreak_or_unclassified','storm_only'))==v['win'],'true win cause classification')
 def pairs(l,r):
  d=collections.Counter()
  for i in range(4):
   for seat in (0,1):
    x=A.get((i,seat,l));y=A.get((i,seat,r))
    if x is not None and y is not None:
     d.update(both_valid=1,right_improved=int(y[0]>x[0]),right_declined=int(y[0]<x[0]),tied=int(y[0]==x[0]),new_active=int(y[1] and not x[1]),lost_active=int(x[1]and not y[1]))
    elif x is not None:d['left_only_valid']+=1
    elif y is not None:d['right_only_valid']+=1
    else:d['both_invalid']+=1
  return d
 for l,r in [('P0','P1'),('P0','P2'),('P1','P2')]:
  d=pairs(l,r);p0=one['strict_pairs'][l+'_vs_'+r];need(all(d[k]==p0.get(k,0)for k in ('both_valid','right_improved','right_declined','tied','new_active','lost_active','left_only_valid','right_only_valid','both_invalid')),'actual paired strict denominators')
  if l=='P0':
   b=two['pairs'][r];need(b['paired_valid']==d['both_valid'] and b['improved']==d['right_improved'] and b['declined']==d['right_declined'] and b['ties']==d['tied'] and b['lost_active']==d['lost_active'] and b['new_active']==d['new_active'],'independent pair count')
 need(one['all_three_common_valid']==sum(all((i,s,arm)in A for arm in M)for i in range(4)for s in (0,1)),'actual all-three common denominator')
 return dict(schema='katatank-r197-fixed24-strict-ordinary-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(registered=24,strict_valid=20,invalid=invalid,actual_applied_decisions=one['total_steps'],original_physics_frames=one['total_frames'],arms=one['stats'],win_causes=one['win_causes'],paired=one['strict_pairs'],all_three_valid=one['all_three_common_valid'],score_serialization_defect=two['source_error']),scope='Fixed ordinary true local 2P cohort, independently precommitted maps; two independent original C all24 physical replays, no held geometry/coordinates/actions given to developer. Frozen wrong score dict key display after gameplay proved not affect execution/stopping/timing. Original aggregate genuinely refused; true point values reconstructed from immutable tapes, all four timeouts preserved unapplied. No official resource/singlefile proof, no Baby, no promotion. Closed geometry excluded future training/development.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='P1 partial WDL increase (3 vs 1) but strict net active wins unchanged at one; one new and one lost active, extra wins include enemy self-hit and mixed. P2 1 win mixed, zero net active, fire visits/windows and true strict kills decrease, one own deadline. True learning chain alone does not establish strength.',acceptance='Keep frozen P1 only as research parent, P2 failure retained. Investigate observed G1 only latest window excluding all prior G0 writer files, 11→3 actual selected fire-visit rows; preregister same P1/24 original reviewed books/576 exposures/72 original steps/seed and only enlarge written copy window to 2492. First independent actual exposure evidence, no held map data. If trained, fresh independent sealed ordinary paired P1/P2/new candidate; no promotion without valid active net gains, no Baby strength unsupported.')])
