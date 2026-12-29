"""Actual fixed48 same-dose retention evaluation, two independent original-C audits; opaque hash-only facts."""
import collections,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r200-actual-fixed48-retention-eval-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R200ActualFixed48RetentionEvaluation' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 fr,a,c,one,two,complete=(read(f[k])for k in ('freeze','authorization','public_commitment','summary','machine','completeness'))
 need(fr['scope']==a['scope']=='R200-retention-fixed48-own-raw-local-development-v1' and a['approved_to_run'] is a['independent_evaluator_pass'] is True and h('freeze')==a['freeze_sha']==one['freeze_sha']==two['freeze_sha']==complete['freeze_sha'] and h('authorization')==one['auth_sha']==two['authorization_sha']==complete['authorization_sha'] and fr['decision_timeout_ms']==100 and fr['startup_timeout_ms']==20000 and fr['serial'] is True and fr['core']==5,'actual frozen independent 48 registered strict clock')
 need(fr['source']['script_sha']==h('evaluator') and fr['public_commitment_sha']==h('public_commitment') and fr['public_commitment']==c and c['count']==8 and c['registered_games']==48 and a['maps_sha']==c['maps_file_commitment'] and len(c['geometry_digests'])==8 and len(set(c['geometry_digests']))==8 and c['P2R'] is None,'independent original prospective new geometry commitment only')
 M=fr['models'];need(set(M)=={'P1','P2','P2R'},'three predeclared examined SWA identities')
 for n in M:
  z=M[n];v=read(f[n.lower()+'_review']);w=v['actual_checkpoint'];need(v['status'].startswith('PASS_') and z['sha']==h(n.lower())==w['candidate_sha'] and z['producer_kind']=='swa' and z['producer_fp']==w['producer_fp']==w['after']['swa_module'] and z['raw']==w['after']['raw'] and z['swa_container']==w['after']['swa'] and z['optimizer']==w['after']['optimizer'] and z['samples']==w['after']['samples'] and z['swa_n']==w['after']['swa_n']>0,'actual independently reviewed correct frozen checkpoint or SWA')
 v=read(f['p2r_review']);w=read(f['p2_review'])
 need(a['p2r_learner_independent_sha']==h('p2r_review') and v['actual_checkpoint']['parent_sha']==w['actual_checkpoint']['parent_sha']==M['P1']['sha'] and v['actual_checkpoint']['before']==w['actual_checkpoint']['before'] and v['actual_checkpoint']['after']['samples']==w['actual_checkpoint']['after']['samples'] and M['P2R']['sha']!=M['P2']['sha'],'true same-parent same-dose counterfactual')
 need(one['may_promote'] is False and one['aggregate_sha']==two['original_aggregate_sha']==complete['aggregate_sha']==h('original_aggregate') and two['original_aggregate_state']=='complete_original_aggregate' and two['independent_report_sha']==h('second_audit') and one['independent_audit_sha']==h('first_audit') and two['other_mismatches']==0 and two['original_serial_log_sha']==h('original_serial_log') and two['original_c_sha']=='8aec1f3d28cf2a123e7eed224cb9555178bba1250bb5078435d832e46341f891' and two['original_c_archive_sha']=='3559de0ed936e3ff94bc11a3e3789a4fbd6447ce37cb6c4758c1b32b4cbeaa22','both independent original-C proofs, original corrected display scores actually match')
 keys=fr['keys'];items=two['verified_keys'];comp=complete['facts']
 need(len(keys)==len(items)==len(comp)==two['registered_keys']==complete['completed']==48 and keys==[x['key']for x in items]==[x['key']for x in comp],'all original keys in original order')
 C=collections.defaultdict(collections.Counter);A={};roster={};unique=set();defs=set();invalid=[];causes=collections.Counter()
 for t,u in zip(items,comp):
  k=t['key'];v0=(k['index'],k['seat'],k['arm']);i,seat,arm=v0
  need(v0 not in unique and i in range(8) and seat in (0,1) and arm in M and t['map_digest']in c['geometry_digests'] and t['strict_valid']==u['valid'] and t['result_sha']==u['result_sha'] and t['tape_sha']==u['trace_sha'],'complete opaque key and physical replay artifact hash')
  unique.add(v0);defs.add(t['map_digest']);tag=(t['map_digest'],t['game_seed_commitment'])
  if i in roster:need(tag==roster[i],'same map and seed commitment across arms and seats')
  roster[i]=tag
  for h0 in ('result_sha','tape_sha','actual_terminal_hash','game_seed_commitment'):need(len(t[h0])==64 and all(x in '0123456789abcdef'for x in t[h0]),'actual digest')
  need(type(t['actual_tick'])is int and t['actual_tick']>=0 and all(len(t[j])==2 and all(type(x)is int and x>=0 for x in t[j])for j in ('shots','hits','self_hits','storm')) and len(t['peaks_ms'])==2 and all(math.isfinite(x)and x>=0 for x in t['peaks_ms']) and math.isfinite(t['startup_ms']) and t['startup_ms']>=0,'real finite replay facts')
  z=C[arm];z.update(registered=1,all_partial_shots=t['shots'][seat],all_partial_hits=t['hits'][seat],all_partial_self_hits=t['self_hits'][seat])
  z['max_own_ms']=max(z['max_own_ms'],t['peaks_ms'][seat]);z['max_opponent_ms']=max(z['max_opponent_ms'],t['peaks_ms'][1-seat]);z['max_startup_ms']=max(z['max_startup_ms'],t['startup_ms'])
  if t['strict_valid']:
   pts=t['actual_points'];score=t['actual_score']
   need(t['actual_terminal'] is True and t['first_invalid'] is None and u['invalid_reason'] is None and max(t['peaks_ms'])<=100 and t['startup_ms']<=20000 and pts in ([100.,0.],[0.,100.],[50.,50.]) and score==pts[seat] and t['original_raw_points']==pts and t['original_raw_score']==score,'strict natural true score equals original display; no post-hoc replacement')
   need(not t['active_clean'] or score==100,'clean active only true win')
   z.update(valid=1,win=int(score==100),draw=int(score==50),loss=int(score==0),clean=int(t['active_clean']),valid_shots=t['shots'][seat],valid_hits=t['hits'][seat],valid_self_hits=t['self_hits'][seat]);A[v0]=(score,t['active_clean'])
   if score==100:
    if t['active_clean']:causes[(arm,'pure_active')]+=1
    elif t['hits'][seat]>0 and t['self_hits'][1-seat]>0:causes[(arm,'own_hit_enemy_self_cofactor')]+=1
    elif t['hits'][seat]==0 and t['self_hits'][1-seat]>0 and t['storm'][1-seat]>0:causes[(arm,'passive_enemy_self_and_storm')]+=1
    else:causes[(arm,'other_nonclean')]+=1
  else:
   w=t['first_invalid'];need(w and u['invalid_reason']==w['reason']=='deadline' and w['ms']>100 and w['applied'] is False and w['tick']==t['actual_tick'] and w['actor']in (0,1) and w['ms']==t['peaks_ms'][w['actor']] and t['actual_terminal'] is False and t['actual_score'] is t['actual_points'] is t['original_raw_score'] is t['original_raw_points'] is None and not t['active_clean'],'actual strict deadline invalid; not applied or score invented')
   z.update(invalid=1);z['own_deadline' if w['actor']==seat else 'opponent_deadline']+=1;invalid.append(dict(key=k,actor=w['actor'],own=w['actor']==seat,tick=w['tick'],ms=w['ms'],applied=False))
 need(len(defs)==len(roster)==8 and len(A)==complete['valid']==39 and len(invalid)==complete['invalid']==9,'all actual fixed48, no retry/replacement')
 for arm,z in C.items():
  j=two['stats'][arm];o=one['stats'][arm];need(j['WDL']==o['WDL']==[z['win'],z['draw'],z['loss']] and j['strict_active_clean']==o['active_clean']==z['clean'] and all(j[k]==o[k]==z[k]for k in ('registered','valid','invalid')) and j['all_partial_shots']==o['all_prefix_shots']==z['all_partial_shots'] and j['all_partial_hits']==o['all_prefix_hits']==z['all_partial_hits'] and j['all_partial_self_hits']==o['all_prefix_self_hits']==z['all_partial_self_hits'] and j['valid_only_hits']==o['valid_hits']==z['valid_hits'] and j['valid_only_self_hits']==o['valid_self_hits']==z['valid_self_hits'] and j['valid_only_windows']==o['valid_fire_windows'] and o['valid_shots']==z['valid_shots'] and all(o[k]==z[k]for k in ('max_own_ms','max_opponent_ms','max_startup_ms')) and o['invalid_roles'].get('own:deadline',0)==z['own_deadline'] and o['invalid_roles'].get('opponent:deadline',0)==z['opponent_deadline'],'exact dual independent counts and timeout roles')
  g=one['win_causes'][arm];need(g['active_clean_kill']==z['clean']==causes[arm,'pure_active'] and sum(g[k]for k in ('active_clean_kill','enemy_self_hit_only','mixed_damage','own_attack_nonclean','referee_tiebreak','referee_tiebreak_or_unclassified','storm_only'))==z['win'],'true clean active vs nonclean, separate independently named mixed causes')
 def pairing(l,r):
  d=collections.Counter()
  for i in range(8):
   for s in (0,1):
    u=A.get((i,s,l));v=A.get((i,s,r))
    if u is not None and v is not None:d.update(both_valid=1,right_improved=int(v[0]>u[0]),right_declined=int(v[0]<u[0]),tied=int(v[0]==u[0]),new_active=int(v[1]and not u[1]),lost_active=int(u[1]and not v[1]))
    elif u is not None:d['left_only_valid']+=1
    elif v is not None:d['right_only_valid']+=1
    else:d['both_invalid']+=1
  return d
 for l,r in [('P1','P2'),('P1','P2R'),('P2','P2R')]:
  name=l+'_vs_'+r;d=pairing(l,r);g=one['strict_pairs'][name];j=two['pairs'][name]
  need(all(d[k]==g.get(k,0)for k in ('both_valid','right_improved','right_declined','tied','new_active','lost_active','left_only_valid','right_only_valid','both_invalid')) and j['paired_valid']==d['both_valid'] and j['improved']==d['right_improved'] and j['declined']==d['right_declined'] and j['ties']==d['tied'] and j['new_active']==d['new_active'] and j['lost_active']==d['lost_active'],'all strictly common paired results independently match')
 need(one['all_three_common_valid']==sum(all((i,s,arm)in A for arm in M)for i in range(8)for s in (0,1))==8,'all independent 3-way common valid denominator')
 return dict(schema='katatank-r200-actual-fixed48-retention-eval-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(registered=48,strict_valid=39,invalid=invalid,actual_applied_decisions=one['total_steps'],original_physics_frames=one['total_frames'],arms=one['stats'],win_causes=one['win_causes'],nonclean_causal_distinction=[dict(model=k[0],cause=k[1],games=n)for k,n in sorted(causes.items())],paired=one['strict_pairs'],all_three_valid=one['all_three_common_valid']),scope='Actual fresh 8 independent ordinary map commitments × both seats × exact three genuine SWA checkpoints P1/P2/P2R, same single-core local strict100ms/20s own raw; two independent original C full48 verification, original correct value scores, all nine deadlines unapplied. Held geometry and action payload not read by development. P2R retention shot/window count increases relative P2 but zero valid wins, no clean active and fails P1; no causal gameplay improvement or promotion, no actual Baby/official assessment.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='True same-parent equal-exposure 2492 retention restores one old active fire label and actual ordinary windows/hits versus P2, but P2R 0/12 valid wins, P2 0/13, nine common pairs all lose; P1 3/14 one true clean and two nonclean, remains only research parent. Nine original timeouts (two own). Expanded window does not fix active strength.',acceptance='Stop repeating window/dose variants. First inspect actual owned-source effective fire/PVT/value/TD, pre/post injury and real terminal sign labels from original training books without held geometry or labels. Address genuinely new data/learning mechanism with pre-registered own responsive full games and actual active success coverage, no copied Baby, then new frozen distinct ordinary and only if sufficient independent true native Baby evidence. Retain existing failed P2/P2R and mismatch/late data. No release.')])
