"""Validate originally stored target symmetry distinct from re-running LCB."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r78-stored-symmetry-student-v1'
def validate_loader_metadata(fix,original,mirror,verified_output,catalog):
 need(original!=catalog and mirror not in (original,catalog),'source/catalog/mirror identity')
 need(fix['actual_loader_replay_rows']==fix['actual_reflected_loader_rows']==238 and fix['rejected_wrong_manifest_and_fake_mirror_receipt'] is True,'loader not actually fixed')
 need(fix['source_receipt']==original and fix['mirrored_registration']==mirror and fix['real_original_loader_output_sha']==verified_output and fix['registered_manifest']==catalog,'wrong strict receipt metadata')
 rows=fix['checks']
 need(len(rows)==16 and len(set((r['mode'],r['index']) for r in rows))==16 and sum(r['rows'] for r in rows)==238 and all(r['actual_source_receipt']==original and r['mirror_registration_receipt']==mirror for r in rows),'wrong per-tape loader receipt')
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R78StoredSymmetry' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);hf=lambda k:H(f[k].read_bytes())
 r=read(f['reflect_reg']);p=read(f['reflect_report']);old=read(f['r77_fail']);fix=read(f['loader_repair']);c=read(f['teacher']);need(hf('r77_fail')==r['r77_failed_summary_sha'] and old['training_allowed'] is False and old['target_exact_games']==15 and hf('reflect_reg')==p['registration_sha'] and hf('teacher')==r['source_report_sha'],'old rejected gate not preserved')
 need(p['all_16_stored_targets_and_physics_pass'] and p['eligible_for_training'] and p['prior_r77_strict_failed'] and len(p['allowed_known_lcb_index_tie'])==1 and p['allowed_known_lcb_index_tie'][0]['game']==[2,1,'control'] and not p['failures'],'stored transformation scope')
 perm=r['action_permutation'];need(len(perm)==37 and sorted(perm)==list(range(37)) and all(perm[perm[i]]==i for i in range(37)),'involution')
 rec={z['key']:z for z in p['successes']};need(len(rec)==16 and p['rows']==238 and p['frames']==1876,'missing physical pairs')
 fields=[('search_visits','<i4','i'),('search_q_wl','<f4','f'),('target_weights','<f8','d'),('target_utilities','<f8','d'),('target_priors','<f8','d'),('target_int16','<i2','h'),('target_normalized','<f8','d'),('target_weight_sq','<f8','d'),('target_utility_sq','<f8','d'),('legal','|b1','?')]
 train=collections.defaultdict(list)
 for g in c['rows']:
  # Source map order is the fixed R75 registration order, not mirror rank.
  orig=next(z for z in read(f['teacher_reg'])['maps'] if z['map_sha']==g['map']);key=f"{orig['index']}-{g['seat']}-{g['mode']}";z=rec[key]
  x=f['teacher'].parent/f'full-{key}'/'actual-search.npz';y=f['reflect_reg'].parent/(key+'.npz');t=f['reflect_reg'].parent/(key+'-tape.json')
  n=z['rows'];need(H(x.read_bytes())==g['labels_sha']==z['source_label_sha'] and H(y.read_bytes())==z['mirror_label_sha'] and H(t.read_bytes())==z['mirror_tape_sha'] and z['all_legal_permutation'] and g['td_rows']==n,'unverified reflected tape')
  for k,dt,fmt in fields:
   a=numeric(x,k,(n,37),dt,fmt);b=numeric(y,k,(n,37),dt,fmt);need(all(tuple(v[i] for i in perm)==w and math.fsum(v)==math.fsum(w) for v,w in zip(a,b)),'not exact stored target '+k)
  cx=numeric(x,'chosen',(n,),'<i8','q');cy=numeric(y,'chosen',(n,),'<i8','q');need(tuple(perm[i] for i in cx)==cy and numeric(x,'td',(n,3,3),'<f4','f')==numeric(y,'td',(n,3,3),'<f4','f'),'wrong rotated action or TD')
  train[g['mode']].append(n)
 need(sum(train['guide'])==158 and sum(train['control'])==80 and sum(z['frames'] for z in rec.values())==1876,'real row or frame counts')
 validate_loader_metadata(fix,hf('teacher_independent'),hf('reflect_reg'),hf('old_verified_corpus'),hf('corpus'))

 reg=read(f['fit_reg']);s=read(f['fit_summary']);ordr=read(f['order']);bits=read(f['bits']);maps=read(f['maps']);ro=read(f['roster']);ev=read(f['eval']);er=read(f['eval_reg']);o=read(f['old_fit'])
 need(hf('reflect_report')==reg['reflection_proof_sha']==s['proof_report_sha'] and hf('fit_reg')==s['fit_registration_sha'] and hf('order')==reg['sample_order_sha']==s['sample_order_sha']==hf('old_order') and hf('bits')==reg['augmentation_bitstream_sha']==s['augmentation_bitstream_sha'] and reg['steps']==len(ordr)==len(bits)==1020 and bits.count(0)==514 and bits.count(1)==506 and hf('old_fit')==reg['old_fit_sha'] and hf('eval')==s['eval_summary_sha'] and hf('roster')==ev['roster_sha'] and hf('eval_reg')==ev['registration_sha'],'matched registration failure')
 fits={};games={};maps_hash=[H(json.dumps(z['map'],sort_keys=True,separators=(',',':')).encode()) for z in maps];need(maps_hash==er['map_hashes'] and len(set(maps_hash))==8,'distinct heldout')
 for a in ('identity','augmented'):
  q=read(f[a+'_fit']);need(q['source']==s['source']==reg['source'] and q['candidate_sha']==hf(a) and q['full_resume'] and q['after']['samples']==q['actual_samples']==8160 and q['real_fire_samples']==1610 and q['before']['samples']==q['before']['swa_count']==0 and len(q['steps'])==1020,'optimizer update')
  seen=collections.defaultdict(set)
  for i,(j,z) in enumerate(zip(ordr,q['steps'])):
   k,ids=j;mode=bits[i] if a=='augmented' else 0;need(z['step']==i+1 and z['game']==k and z['rows']==ids and z['reflection']==mode and len(ids)==8 and all(0<=v<train['guide'][k] for v in ids) and z['metrics']['samples']==8*(i+1),'unmatched random batch');seen[mode].update((k,l) for l in ids)
  need(all(len(v)==158 for v in seen.values()) and len(seen)==(2 if a=='augmented' else 1),'missing real row exposure')
  if a=='identity':need(hf(a)==hf('old_weight')==o['candidate_sha'] and q['after']==o['after'],'identity not exact match')
  d=q['blocks'][-1];fits[a]=dict(ranks=d['diag']['rank'],original_exact=d['original_training']['exact'],fire_exact=d['original_training']['fire_exact'],bits={k:sum(s['reflection']==k for s in q['steps']) for k in seen},same_initial=q['init_tensor_sha'],source_rows=158)
 need(fits['identity']['same_initial']==fits['augmented']['same_initial'],'not same initialization')
 for a in ('initial','identity','augmented'):
  q=read(f[a+'_eval']);need(q['registration_sha']==hf('eval_reg') and q['roster_sha']==hf('roster') and q['model']['sha']==hf(a) and ev['arms'][a]['report_sha']==hf(a+'_eval'),'evaluation wrong source')
  count=collections.Counter();seen=set()
  for z in q['facts']:
   i=z['index'];k=z['seat'];need((i,k) not in seen and i in range(8) and k in (0,1) and z['map']==maps_hash[i] and z['game_seed']==maps[i]['seed'] and z['model_sha']==hf(a),'foreign replay');seen.add((i,k));d=f[a+'_eval'].parent;t=d/f'{i}-{k}-tape.json';g=d/f'{i}-{k}-funnel.json';need(H(t.read_bytes())==z['tape_sha'] and H(g.read_bytes())==z['funnel_sha'],'missing tape/funnel');fu=read(g);p0=read(t);need(len(p0)==len(fu)==(z['tick']+3)//4 and all(x[0]==y['tick']==i*4 and bool(x[1][k].get('fire',False))==bool(y['request']) for i,(x,y) in enumerate(zip(p0,fu))),'incomplete action trace')
   late=[v['tick'] for v in fu if v['decision_ms']>100];need(z['timeout_ticks']==late and z['valid']==(not late) and abs(z['decision_ms']['max']-max(v['decision_ms'] for v in fu))<1e-8,'bad elapsed time')
   count['attempts']+=1;count['valid']+=z['valid'];count['losses']+=z['valid'] and z['score']==0;count['wins']+=z['valid'] and z['score']==100;count['hit']+=sum(e['owner']==k and e['victim']!=k for e in z['events']);count['shots']+=sum(v['emitted'] for v in fu);count['selfhit']+=sum(e['owner']==e['victim']==k for e in z['events']);count['pre_windows']+=z['pre_damage_certified']
  need(len(seen)==16,'missing paired games');games[a]=dict(count)
 return dict(schema='katatank-r78-stored-target-augmentation-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(original_LCB_recompute_still_failed=True,physical_games=16,physical_frames=1876,stored_target_rows=238,loader_fix=fix,training=fits,local_games=games),scope='Stored target reflection is a mathematically exact transformation on these complete original physical tapes. No claim of rerunning LCB, independent mirror wins, full Go 8-way parity or Baby/official resource. Matched student no promotion.',may_promote=False,open=[dict(id='STORED_REFLECTION_AND_DATA_DIVERSITY',diagnosis='One physical reflection of all original stored targets is valid and now explicitly admitted using the actual independent source receipt. Same-budget randomized augmentation improves numeric rank but not matched pure-student outcomes or independent offensive wins.',acceptance='Retain validated stored-target symmetry as optional original training procedure; generate genuinely new diverse natural-terminal original-search datasets including negative examples, multi-action processed targets and actual alternative exploration. Compare affordable original V15 capacities with actual local deadlines and later verified true native standard opponent, no mirror win double-counting.')])
