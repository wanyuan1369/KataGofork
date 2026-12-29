"""Append-only non-promoting auxiliary evidence. Reviewers provide typed local
manifests, not commands. The main accepted training queue remains authoritative.
A new run of the same type can be ingested with no rewrite of planner code.
"""
import argparse,fcntl,hashlib,json,os,re,tempfile
from pathlib import Path
from katatank.duel_course_review import derive as six_arm_review,need,H,inside
from katatank.duel_fire_mass_review import run as mass_review
from katatank.duel_projection_match_review import run as match_review,SCHEMA as MATCH
from katatank.duel_r136_method_receipt import SCHEMA as R136_METHOD,run as r136_method
from katatank.duel_r181_stop_latch_receipt import SCHEMA as R181_LATCH,run as r181_latch
from katatank.duel_r187_r188_receipt import SCHEMA as R187_R188,run as r187_r188
from katatank.duel_r197_generation_receipt import SCHEMA as R197_GEN,run as r197_gen
from katatank.duel_r203_course_stage_prereg_receipt import SCHEMA as R203_PREREG,run as r203_prereg
from katatank.duel_r201_actual_attack_coverage_receipt import SCHEMA as R201_COVER,run as r201_cover
from katatank.duel_r204_value_calibration_receipt import SCHEMA as R204_VALUE,run as r204_value
from katatank.duel_r200_fixed48_strict_receipt import SCHEMA as R200_FINAL,run as r200_final
from katatank.duel_r203_shuffle_restore_receipt import SCHEMA as R203_SHUFFLE,run as r203_shuffle
from katatank.duel_r200_retention_actual_fit_receipt import SCHEMA as R200_FIT,run as r200_fit
from katatank.duel_r200_retention_prereg_receipt import SCHEMA as R200_PRE,run as r200_pre
from katatank.duel_r197_final_strict_receipt import SCHEMA as R197_FINAL,run as r197_final
from katatank.duel_r197_second_learner_receipt import SCHEMA as R197_SECOND,run as r197_second
from katatank.duel_r197_learner_receipt import SCHEMA as R197_LEARN,run as r197_learn
from katatank.duel_r194_evasion_short_receipt import SCHEMA as R194_EVASION,run as r194_evasion
from katatank.duel_r195_suffix_receipt import SCHEMA as R195_SUFFIX,run as r195_suffix
from katatank.duel_r193_wall_short_receipt import SCHEMA as R193_WALL,run as r193_wall
from katatank.duel_r193_r194_moving_flight_receipt import SCHEMA as R193_R194,run as r193_r194
from katatank.duel_r191_rank_r192_prefire_receipt import SCHEMA as R191_R192,run as r191_r192
from katatank.duel_r191_native_receipt import SCHEMA as R191_NATIVE,run as r191_native
from katatank.duel_r184_r186_receipt import SCHEMA as R184_R186,run as r184_r186
from katatank.duel_r181_course_receipt import SCHEMA as R181_COURSE,run as r181_course
from katatank.duel_r181_startup_receipt import SCHEMA as R181_START,run as r181_start
from katatank.duel_r182_receipt import SCHEMA as R182_CACHE,run as r182_cache
from katatank.duel_r179_ingress_receipt import SCHEMA as R179_INGRESS,run as r179_ingress
from katatank.duel_r177_receipt import SCHEMA as R177_SERIAL,run as r177_serial
from katatank.duel_r180_receipt import SCHEMA as R180_PROFILE,run as r180_profile
from katatank.duel_r178_receipt import SCHEMA as R178_TERMINAL,run as r178_terminal
from katatank.duel_r176_paths_receipt import SCHEMA as R176_PATHS,run as r176_paths
from katatank.duel_r175_value_receipt import SCHEMA as R175_VALUE,run as r175_value
from katatank.duel_r174_eval_receipt import SCHEMA as R174_EVAL,run as r174_eval
from katatank.duel_r174_motion_receipt import SCHEMA as R174_MOTION,run as r174_motion
from katatank.duel_r175_receipt import SCHEMA as R175_DIAG,run as r175_diag
from katatank.duel_r167_receipt import SCHEMA as R167_PAIR,run as r167_pair
from katatank.duel_r166_receipt import SCHEMA as R166_PAIR,run as r166_pair
from katatank.duel_r160_receipt import SCHEMA as R160_RAW,run as r160_raw
from katatank.duel_r158_receipt import SCHEMA as R158_HELD,run as r158_held
from katatank.duel_r157_receipt import SCHEMA as R157_FIT,run as r157_fit
from katatank.duel_r152_upstream_receipt import SCHEMA as R152_DRIFT,run as r152_drift
from katatank.duel_r154_r156_receipt import SCHEMA as R154_R156,run as r154_r156
from katatank.duel_r148_r151_receipt import SCHEMA as R148_R151,run as r148_r151
from katatank.duel_r149_receipt import SCHEMA as R149_PRIOR,run as r149_prior
from katatank.duel_r142_receipt import SCHEMA as R142_EQ,run as r142_eq
from katatank.duel_r141_r146_receipt import SCHEMA as R141_R146,run as r141_r146
from katatank.duel_r140_receipt import SCHEMA as R140_SEARCH,run as r140_search
from katatank.duel_r145_receipt import SCHEMA as R145_TURN,run as r145_turn
from katatank.duel_r139_receipt import SCHEMA as R139_FIT,run as r139_fit
from katatank.duel_r138_avoidance_receipt import SCHEMA as R138_AVOIDANCE,run as r138_avoidance
from katatank.duel_r137_conditioned_receipt import SCHEMA as R137_CONDITIONED,run as r137_conditioned
from katatank.duel_r136_raw_response_receipt import SCHEMA as R136_RAW,run as r136_raw
from katatank.duel_r135_course_receipt import SCHEMA as R135_COURSE,run as r135_course
from katatank.duel_r134_control_receipt import SCHEMA as R134_CONTROL,run as r134_control
from katatank.duel_r135_performance_receipt import SCHEMA as R135_PERF,run as r135_perf
from katatank.duel_r135_native_gate_receipt import SCHEMA as R135_GATE,run as r135_gate
from katatank.duel_r134_asymmetry_receipt import SCHEMA as R134_ASYMMETRY,run as r134_asymmetry
from katatank.duel_r133_course_receipt import SCHEMA as R133_COURSE,run as r133_course
from katatank.duel_r131_r132_receipt import SCHEMA as R131_R132,run as r131_r132
from katatank.duel_r128_r130_receipt import run as r128_r130,SCHEMA as R128_R130
from katatank.duel_r127_r129_receipt import run as r127_r129,SCHEMA as R127_R129
from katatank.duel_r126_native_receipt import run as r126_native,SCHEMA as R126_NATIVE
from katatank.duel_r123_r125_receipt import run as r123_r125,SCHEMA as R123_R125
from katatank.duel_r121_r122_receipt import run as r121_r122,SCHEMA as R121_R122
from katatank.duel_r119_r120_receipt import run as r119_r120,SCHEMA as R119_R120
from katatank.duel_r117_r118_receipt import run as r117_r118,SCHEMA as R117_R118
from katatank.duel_r115_r116_receipt import run as r115_r116,SCHEMA as R115_R116
from katatank.duel_r114_recovery_receipt import run as r114_recovery,SCHEMA as R114_RECOVERY
from katatank.duel_r89_partial_receipt import run as r89_partial,SCHEMA as R89_PARTIAL
from katatank.duel_r101_copy_receipt import run as r101_copy,SCHEMA as R101_COPY
from katatank.duel_r105_zone_receipt import run as r105_zone,SCHEMA as R105_ZONE
from katatank.duel_r96_route_receipt import run as r96_route,SCHEMA as R96_ROUTE
from katatank.duel_r97_soft_receipt import run as r97_soft,SCHEMA as R97_SOFT
from katatank.duel_r98_longwall_receipt import run as r98_longwall,SCHEMA as R98_LONGWALL
from katatank.duel_r99_wall_observation_receipt import run as r99_wall,SCHEMA as R99_WALL
from katatank.duel_r95_motion_receipt import run as r95_motion,SCHEMA as R95_MOTION
from katatank.duel_r92_mix_receipt import run as r92_mix,SCHEMA as R92_MIX
from katatank.duel_r93_funnel_receipt import run as r93_funnel,SCHEMA as R93_FUNNEL
from katatank.duel_r94_env_receipt import run as r94_env,SCHEMA as R94_ENV
from katatank.duel_r90_continuation_receipt import run as r90_course,SCHEMA as R90_COURSE
from katatank.duel_r87_ego_receipt import run as r87_ego,SCHEMA as R87_EGO
from katatank.duel_r88_rank_receipt import run as r88_rank,SCHEMA as R88_RANK
from katatank.duel_r91_mechanics_receipt import run as r91_mech,SCHEMA as R91_MECH
from katatank.duel_r81_perf_receipt import run as r81_perf,SCHEMA as R81_PERF
from katatank.duel_r83_warmup_receipt import run as r83_warmup,SCHEMA as R83_WARMUP
from katatank.duel_r84_row_receipt import run as r84_rows,SCHEMA as R84_ROWS
from katatank.duel_r85_ego_receipt import run as r85_ego,SCHEMA as R85_EGO
from katatank.duel_r86_registered_receipt import run as r86_registered,SCHEMA as R86_REG
from katatank.duel_r82_local_diagnostic_receipt import run as r82_local,SCHEMA as R82_LOCAL
from katatank.duel_r80_capacity_receipt import run as r80_cap,SCHEMA as R80_CAP
from katatank.duel_r79_course_receipt import run as r79_course,SCHEMA as R79_COURSE
from katatank.duel_r78_stored_aug_receipt import run as r78_aug,SCHEMA as R78_AUG
from katatank.duel_r77_behavior_reflect_receipt import run as r77_matched,SCHEMA as R77_MATCHED
from katatank.duel_r76_matched_receipt import run as r76_matched,SCHEMA as R76_MATCHED
from katatank.duel_r75_student_receipt import run as r75_student,SCHEMA as R75_STUDENT
from katatank.duel_r75_guide_receipt import run as r75_guide,SCHEMA as R75_GUIDE
from katatank.duel_r74_matched_receipt import run as r74_matched,SCHEMA as R74_MATCHED
from katatank.duel_r73_findings_receipt import run as r73_findings,SCHEMA as R73_FINDINGS
from katatank.duel_motion_pair_receipt import run as motion_pair,SCHEMA as MOTION_PAIR
from katatank.duel_evidence_recovery import run as evidence_recovery,SCHEMA as RECOVERY
from katatank.duel_own_generation_receipt import run as own_gen_receipt,SCHEMA as OWN_GEN
from katatank.duel_fresh_search_receipt import run as fresh_search_receipt,SCHEMA as FRESH_SEARCH
from katatank.duel_isolated_lineage_receipt import run as isolated_receipt,SCHEMA as ISOLATED
from katatank.duel_forked_training_receipt import run as fork_receipt,SCHEMA as FORK_PVT
from katatank.duel_ray_receipt import run as ray_diag,SCHEMA as RAY_DIAG
from katatank.duel_coverage_receipt import run as fire_coverage,SCHEMA as FIRE_COVERAGE
from katatank.duel_bridge_receipt import run as own_bridge,SCHEMA as OWN_BRIDGE
from katatank.duel_reach_transfer_review import run as fixed_motion,SCHEMA as FIXED_MOTION
from katatank.duel_standard_counterfactual_review import run as original_cf,SCHEMA as ORIGINAL_CF
from katatank.duel_native_window_review import run as native_window_review,SCHEMA as NATIVE_WINDOW
from katatank.duel_native_multiseed_review import run as native_multi_review,SCHEMA as NATIVE_MULTI
from katatank.duel_learning_collapse_review import run as collapse_review,SCHEMA as COLLAPSE
from katatank.duel_head_transfer_review import run as reset_review,SCHEMA as RESET
from katatank.duel_optimizer_feature_review import run as optimizer_feature_review,SCHEMA as OPT_FEATURE
from katatank.duel_beam_transfer_review import run as beam_review,SCHEMA as BEAM
from katatank.duel_generation_native_review import run as generation_review,SCHEMA as GENERATION
from katatank.duel_learning_method_review import run as method_review,SCHEMA as METHOD
from katatank.duel_processed_review import run as processed_review,SCHEMA as PROCESSED
def derive(root,manifest,parent):
 schema=json.loads(Path(manifest).read_bytes()).get("schema");handlers={R203_PREREG:r203_prereg,R201_COVER:r201_cover,R204_VALUE:r204_value,R200_FINAL:r200_final,R203_SHUFFLE:r203_shuffle,R200_FIT:r200_fit,R200_PRE:r200_pre,R197_FINAL:r197_final,R197_SECOND:r197_second,R197_GEN:r197_gen,R197_LEARN:r197_learn,R194_EVASION:r194_evasion,R195_SUFFIX:r195_suffix,R193_R194:r193_r194,R193_WALL:r193_wall,R191_R192:r191_r192,R191_NATIVE:r191_native,R187_R188:r187_r188,R181_LATCH:r181_latch,R181_COURSE:r181_course,R184_R186:r184_r186,R181_START:r181_start,R182_CACHE:r182_cache,R179_INGRESS:r179_ingress,R177_SERIAL:r177_serial,R180_PROFILE:r180_profile,R178_TERMINAL:r178_terminal,R176_PATHS:r176_paths,R175_VALUE:r175_value,R174_EVAL:r174_eval,R174_MOTION:r174_motion,R175_DIAG:r175_diag,R167_PAIR:r167_pair,R166_PAIR:r166_pair,R160_RAW:r160_raw,R158_HELD:r158_held,R157_FIT:r157_fit,R152_DRIFT:r152_drift,R154_R156:r154_r156,R148_R151:r148_r151,R149_PRIOR:r149_prior,R142_EQ:r142_eq,R141_R146:r141_r146,R140_SEARCH:r140_search,R145_TURN:r145_turn,R139_FIT:r139_fit,R136_METHOD:r136_method,R138_AVOIDANCE:r138_avoidance,R137_CONDITIONED:r137_conditioned,R136_RAW:r136_raw,R135_COURSE:r135_course,R134_CONTROL:r134_control,R135_PERF:r135_perf,R135_GATE:r135_gate,R134_ASYMMETRY:r134_asymmetry,R133_COURSE:r133_course,R131_R132:r131_r132,R128_R130:r128_r130,R127_R129:r127_r129,R126_NATIVE:r126_native,R123_R125:r123_r125,R121_R122:r121_r122,R119_R120:r119_r120,R117_R118:r117_r118,R115_R116:r115_r116,R114_RECOVERY:r114_recovery,R89_PARTIAL:r89_partial,R101_COPY:r101_copy,R105_ZONE:r105_zone,R98_LONGWALL:r98_longwall,R96_ROUTE:r96_route,R97_SOFT:r97_soft,R99_WALL:r99_wall,R95_MOTION:r95_motion,R92_MIX:r92_mix,R93_FUNNEL:r93_funnel,R94_ENV:r94_env,R90_COURSE:r90_course,R87_EGO:r87_ego,R88_RANK:r88_rank,R91_MECH:r91_mech,R81_PERF:r81_perf,R83_WARMUP:r83_warmup,R84_ROWS:r84_rows,R85_EGO:r85_ego,R86_REG:r86_registered,R80_CAP:r80_cap,R82_LOCAL:r82_local,R79_COURSE:r79_course,R78_AUG:r78_aug,R77_MATCHED:r77_matched,R76_MATCHED:r76_matched,R75_STUDENT:r75_student,R75_GUIDE:r75_guide,R74_MATCHED:r74_matched,R73_FINDINGS:r73_findings,MOTION_PAIR:motion_pair,RECOVERY:evidence_recovery,OWN_GEN:own_gen_receipt,FRESH_SEARCH:fresh_search_receipt,ISOLATED:isolated_receipt,FORK_PVT:fork_receipt,RAY_DIAG:ray_diag,FIRE_COVERAGE:fire_coverage,OWN_BRIDGE:own_bridge,FIXED_MOTION:fixed_motion,ORIGINAL_CF:original_cf,NATIVE_WINDOW:native_window_review,NATIVE_MULTI:native_multi_review,COLLAPSE:collapse_review,RESET:reset_review,OPT_FEATURE:optimizer_feature_review,BEAM:beam_review,GENERATION:generation_review,METHOD:method_review,MATCH:match_review,PROCESSED:processed_review,"katatank-own-course-six-arm-review-v1":six_arm_review,"katatank-own-course-fire-mass-v1":mass_review}
 if schema not in handlers:raise ValueError("unreviewed observation schema")
 return handlers[schema](root,manifest,parent)
def canonical(z):return (json.dumps(z,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode()
def atomic(p,data):
 fd,temp=tempfile.mkstemp(dir=p.parent)
 try:
  with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
  os.replace(temp,p)
  fd=os.open(p.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
 finally:
  if os.path.exists(temp):os.unlink(temp)
def enroll(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest).resolve();need(root in mf.parents,'manifest outside private root')
 record=derive(root,mf,parent);need(re.fullmatch(r'[A-Za-z0-9-]{1,50}',record['batch']),'unsafe batch ID');d=root/'research-observations';d.mkdir(exist_ok=True);p=d/'index.json';key=record['batch']
 with (d/'lock').open('a+b') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);old=json.loads(p.read_bytes()) if p.exists() else dict(schema='katatank-nonpromoting-observations-v1',records=[])
  name='receipt-'+key+'.json';ref=dict(id=key,file=name,sha256=H(canonical(record)),manifest=mf.relative_to(root).as_posix(),manifest_sha256=H(mf.read_bytes()),parent=parent)
  found=[z for z in old['records'] if z['id']==key]
  if found:
   need(found==[ref] and (d/name).read_bytes()==canonical(record),'observation id reused or receipt changed');return ref
  if (d/name).exists():need((d/name).read_bytes()==canonical(record),'orphan receipt differs')
  else:atomic(d/name,canonical(record))
  old['records'].append(ref);atomic(p,canonical(old));return ref
def current(root,parent):
 root=Path(root).resolve();d=root/'research-observations';idx=json.loads((d/'index.json').read_bytes());need(idx['schema']=='katatank-nonpromoting-observations-v1','index schema')
 out=[];seen=set()
 for z in idx['records']:
  key=z['id'];need(re.fullmatch(r'[A-Za-z0-9-]{1,50}',key) and key not in seen and z['file']=='receipt-'+key+'.json','invalid/duplicate receipt');seen.add(key)
  if parent!=z['parent']:continue
  ref=inside(root,z['manifest']);raw=(d/z['file']).read_bytes()
  need(H(raw)==z['sha256'] and H(ref.read_bytes())==z['manifest_sha256'],'manifest/receipt changed')
  x=derive(root,ref,parent);need(canonical(x)==raw and x['may_promote'] is False,'evidence no longer matches observations')
  out.append(dict(id=key,manifest_sha256=z['manifest_sha256'],receipt_sha256=z['sha256'],scope=x['scope'],open=x['open'],facts=x['facts'],may_promote=False))
 need({p.name for p in d.glob('receipt-*.json')}=={z['file'] for z in idx['records']},'unindexed or missing receipt')
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--private',required=True);p.add_argument('--parent',required=True);p.add_argument('--enroll-reviewed-manifest');a=p.parse_args()
 if a.enroll_reviewed_manifest:enroll(a.private,a.enroll_reviewed_manifest,a.parent)
 print(json.dumps(current(a.private,a.parent),indent=2))
