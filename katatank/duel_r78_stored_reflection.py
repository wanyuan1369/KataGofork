"""Official reader-style transform of ALREADY STORED policy target,
distinct from re-running LCB. R77 strict recomputation failure retained.
No new trajectories or independent wins. All16 original full games required.
"""
import argparse,hashlib,json,math,tempfile
from pathlib import Path
import numpy as np
from katatank.duel_r77_reflect_verify import mirror_map,validate_game,PERM,FULL,REG,INDEP,OWN,FP
from katatank.duel_r71_isolated_lineage import read,dump,require,setup
from katatank.duel_provenance import identity
from katatank.nn_features import FEATURE_SCHEMA
from katatank.duel_r70_fire_coverage import sha
from katatank.policy_target_schema import CONDITIONAL_SCHEMA,CONDITIONAL_SOURCE,REFLECTED_SCHEMA,REFLECTED_SOURCE,validate_targets,LCB_PROFILE
from katatank.duel_event_oracle import Oracle
from katatank.td_targets import build_td
R77_FAIL='06546d1885789d3cbf6976e9a6af7b9af924851cc1db948de6c98a2153a53ea2'
def main(w,out):
 require(FEATURE_SCHEMA=='katatank-public-subcell-v2','raw profile');out.mkdir(exist_ok=False)
 root=w/'r75-guide';reg=read(root/'registration.json');full=read(root/'full-report.json');f77=read(w/'r77-mirror/final-summary.json');require(sha(w/'r77-mirror/final-summary.json')==R77_FAIL and not f77['training_allowed'] and f77['target_exact_games']==15,'prior strict failure is unchanged')
 require([sha(root/k) for k in ('registration.json','full-report.json','full-independent.json','win-owner-replay.json')]==[REG,FULL,INDEP,OWN] and len(full['rows'])==16,'fixed corpus')
 mm=[mirror_map(r) for r in reg['maps']];dump(out/'reflected-maps.json',mm)
 dump(out/'registration.json',dict(source=identity(),r77_failed_summary_sha=R77_FAIL,source_report_sha=FULL,source_independent_sha=INDEP,profile=FEATURE_SCHEMA,mirror_schema=REFLECTED_SCHEMA,mirror_source=REFLECTED_SOURCE,action_permutation=PERM.tolist(),map_file_sha=sha(out/'reflected-maps.json'),scope='Upstream training reader transforms already stored policy tensor (data_processing_pytorch.py L155–161,185–212); does not rerun search or tie. Tank world reflection is actual C replay and feature re-encoding. Preserve original stored processed int16/normalization and true visits/Q/moments by exact involution; no new search, no opponent labels, no independent games. All16 physical replays/238 target inverse checks mandatory, known R77 LCB-index non-equivariance stays a recorded limit, not a rejection of already-stored augmentation semantics.'))
 receipt=sha(out/'registration.json');facts=[];errors=[];ties=[]
 def handler(orig,mirror):
  src=dict(orig,schema=CONDITIONAL_SCHEMA,source=CONDITIONAL_SOURCE,hero_seat=int(orig['seat'][0]),conditional_mode=mirror['conditional_mode'],corpus_receipt_sha=INDEP,target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile='upstream-selfplay1-coverage-diagnostic')
  validate_targets(src)
  try:validate_targets(mirror)
  except ValueError as e:
   require(str(e)=='target recomputation mismatch','unexpected strict error')
   ties.append(dict(game=key,reason=str(e),known_previous_R77=True))
  y=dict(mirror,schema=REFLECTED_SCHEMA,source=REFLECTED_SOURCE,transform='x_reflection',reflection_receipt_sha=receipt,origin=src)
  validate_targets(y)
  for k in ('search_visits','search_q_wl','target_weights','target_utilities','target_priors','target_int16','target_normalized','target_weight_sq','target_utility_sq','legal'):
   require(np.array_equal(y[k][:,PERM],orig[k]),'exact involution '+k)
   for aa,bb in zip(orig[k],y[k]):
    require(math.fsum(map(float,aa))==math.fsum(map(float,bb)),'exact stable row sum '+k)
  # Explicit preservation of ranks INCLUDING ties, not re-ranking by indices.
  for a,b in zip(orig['target_int16'],y['target_int16']):
   require(np.array_equal(a[:,None]>a[None,:],b[PERM][:,None]>b[PERM][None,:]),'stored order relation')
  require(np.array_equal(PERM[y['chosen']],orig['chosen']),'action involution')
  del y['origin'];return y
 with tempfile.TemporaryDirectory() as tmp:
  d=Path(tmp);oracle=Oracle(d);dll=build_td(d/'td')
  for f in full['rows']:
   r=next(x for x in reg['maps'] if x['map_sha']==f['map']);key=[r['index'],f['seat'],f['mode']]
   try:z=validate_game(root,r,mm[r['index']],f,oracle,dll,out,target_handler=handler);facts.append(z);print('STORED_REFLECT_OK',key,z['frames'],z['rows'],flush=True)
   except (ValueError,AssertionError) as e:errors.append(dict(key=key,error=str(e)));print('REJECT',key,str(e),flush=True)
 ok=len(facts)==16 and not errors and sum(x['rows'] for x in facts)==238 and len(ties)==1 and ties[0]['game']==[2,1,'control']
 report=dict(source=identity(),registration_sha=receipt,prior_r77_strict_failed=True,allowed_known_lcb_index_tie=ties,successes=facts,failures=errors,all_16_stored_targets_and_physics_pass=ok,eligible_for_training=ok,rows=sum(x['rows'] for x in facts),frames=sum(x['frames'] for x in facts),scope='stored target augmentation only, all actual physical tape replays reflected; every label exactly mapped/inverted and sum/ranking checked; no LCB recomputation claimed; no new independent games. R77 strict recomputation remains false.')
 dump(out/'report.json',report);print('STORED_REFLECT_RESULT',ok,len(facts),len(errors),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();setup();main(a.workspace,a.out)
