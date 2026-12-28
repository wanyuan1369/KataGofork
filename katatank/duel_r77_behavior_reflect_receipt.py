"""Two distinct rejected R77 experiments. No retrospective gate changes."""
import collections,math
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_fresh_search_receipt import dist,gzip_data
from katatank.duel_forked_training_receipt import totals
import json
SCHEMA='katatank-r77-original-behavior-reflection-failure-v1'
def temp_prob(weights,t):
 need(t>0 and all(x>=0 and math.isfinite(x) for x in weights) and max(weights)>0,'invalid policy weights')
 top=max(weights);return totals(tuple((x/top)**(1/t) for x in weights))
def temp(f):
 r=read(f['temp_reg']);s=read(f['temp_report']);a=read(f['temp_audit']);formula=read(f['temp_formula']);paired=read(f['temp_paired'])
 Hf=lambda k:H(f[k].read_bytes());need(Hf('temp_reg')==s['registration_sha'] and Hf('temp_report')==a['report_sha']==paired['report_sha'] and s['advance_gate'] is False and r['budget']==16 and r['depth']==2 and r['guide']['post_noise_mix']==dict(low=.2,schedule=.2),'same prior/budget')
 need(formula['source']==r['source'] and formula['turns_checked']==1801 and formula['interpolation_max_abs_error']==0 and formula['behavior_cpp_roots']==151 and formula['behavior_max_abs_error']<1e-12,'actual original-formula check missing')
 m={z['map_sha']:z['index'] for z in r['maps']};need(len(m)==4 and len(s['rows'])==len(a['facts'])==16,'root coverage')
 rr={(j['map'],j['seat'],j['mode']):j for j in a['facts']};seen=set();out=collections.defaultdict(collections.Counter)
 for j in s['rows']:
  k=(j['map'],j['seat'],j['mode']);i=m[k[0]];seat=k[1];arm=k[2];need(k in rr and k not in seen and seat in (0,1) and arm in ('low','schedule') and j['terminal'] is False and j['td_rows']==0,'censored only');seen.add(k)
  d=f['temp_reg'].parent/f'contact-{i}-{seat}-{arm}';tr=d/'trace.json.gz';p=d/'actual-search.npz';need(H(tr.read_bytes())==j['trace_sha']==rr[k]['trace_sha'] and H(p.read_bytes())==j['labels_sha']==rr[k]['labels_sha'],'trace SHA')
  x=json.loads(gzip_data(tr));n=j['roots'];need(len(x['actual'])==len(x['search'])==n,'incomplete actual decisions')
  raw=numeric(p,'search_visits',(n,37),'<i4','i');legal=numeric(p,'legal',(n,37),'|b1','?');target=numeric(p,'target_normalized',(n,37),'<f8','d');ch=numeric(p,'chosen',(n,),'<i8','q');z=out[arm];z['roots']+=1;z['decisions']+=n;z['hits']+=len(j['hits']);z['selfhits']+=len(j['self_hits']);z['prehit']+=j['strict_preinjury_hit'];z['windows']+=bool(j['windows'])
  for i,(e,t) in enumerate(zip(x['actual'],x['search'])):
   tick=e['tick'];T=.15 if arm=='low' else .15+(.75-.15)*.5**(((tick-60)/4)/19);need(tick==i*4+60==t['tick'] and abs(e['behavior_temperature']-T)<1e-12 and abs(t['behavior_temperature']-T)<1e-12,'changed actual temperature mapping')
   p0=temp_prob(t['behavior_weights'],T);dist(t['behavior_prob'],legal[i]);need(max(abs(a-b) for a,b in zip(p0,t['behavior_prob']))<1e-12 and legal[i][ch[i]] and ch[i]==e['chosen']==t['chosen'],'behavior probability')
   hint=e['hint'];need(abs((1-p0[hint])-e['nonhint_probability'])<1e-10 and sum(raw[i])==16,'alternative probability or budget');z['nonhint_mass']+=1-p0[hint];z['nonhint_actual']+=hint!=ch[i];z['multi_visited']+=sum(v>0 for v in raw[i])>1;z['multi_processed']+=sum(v>0 for v in target[i])>1;z['over100']+=e['total_ms']>100
 need(sum(z['decisions'] for z in out.values())==151 and all(v['roots']==8 for v in out.values()) and all(out[k]['nonhint_actual']==s['stats'][k]['alternatives_chosen'] for k in out) and len(paired['facts'])==8,'failed compare scope')
 return {k:dict(v) for k,v in out.items()}
def mirror(f):
 r=read(f['mirror_report']);s=read(f['mirror_summary']);ph=read(f['mirror_physical']);m=read(f['mirror_mismatch']);Hf=lambda k:H(f[k].read_bytes())
 need(Hf('mirror_reg')==s['registration_sha']==r['registration_sha'] and Hf('mirror_report')==s['report_sha'] and Hf('mirror_physical')==s['failed_physical_sha'] and Hf('mirror_mismatch')==s['target_order_failure_sha'],'missing physical/label proof')
 need(s['training_allowed'] is False and s['training_steps']==s['student_eval_games']==0 and r['all_games_pass'] is False and r['eligible_for_training'] is False and len(r['successes'])==15 and len(r['failures'])==1 and len(m['mismatches'])==1 and ph['exact_mask_and_event_replay_passed'],'strict failure altered')
 for z in r['successes']:
  name=z['key'];p=f['mirror_reg'].parent/(name+'.npz');t=f['mirror_reg'].parent/(name+'-tape.json');need(H(p.read_bytes())==z['mirror_label_sha'] and H(t.read_bytes())==z['mirror_tape_sha'] and z['all_legal_permutation'] and z['all_targets_recompute'],'changed successful intermediate')
 q=m['mismatches'][0];a=totals(q['expected_int16']);b=totals(q['recomputed_int16']);delta=max(abs(x-y) for x,y in zip(a,b));diag=q['diag'];need(q['row']==9 and q['tick']==96 and a[31]==1/7 and b[31]==1/4 and abs(delta-q['max_prob_delta'])<1e-12 and diag['lcb'][-1]==diag['lcb'][-2] and q['int16_exact'] is False,'actual tied LCB mismatch')
 need(sum(z['frames'] for z in r['successes'])+ph['checked_frames']==s['physical_complete_frames']==1876 and sum(z['rows'] for z in r['successes'])+ph['checked_rows']==s['physical_replayed_rows']==238,'incomplete physics')
 return dict(physical_games=16,physical_frames=1876,physical_rows=238,strict_target_games=15,strict_target_rows=228,failed_key=ph['key'],tie_tick=q['tick'],old_action31=a[31],rerun_action31=b[31],same_lcb=diag['lcb'][-1],trained_rows=0,max_prob_delta=delta)
def run(root,manifest,parent):
 root=Path(root).resolve();p=Path(manifest);m=read(p);need(m['schema']==SCHEMA and m['id']=='R77BehaviorAndReflect' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m)
 return dict(schema='katatank-r77-original-options-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(p.read_bytes()),facts=dict(temp=temp(f),mirror=mirror(f)),scope='Actual original behavior schedule in finite own-game response experiments, no natural terminal TD; separate physical reflection passes but strict original label recalculation fails on real equal-LCB tie; no augmentation training, official or Baby result.',may_promote=False,open=[dict(id='ORIGINAL_STORED_TARGET_TRANSFORM_NOT_RESEARCH',diagnosis='Original early-temperature increased actual sampled alternatives but worsened immediate attack and the full-course gate failed. Exact native replay reflection preserved physical/game constraints, but rerunning LCB in mirrored action index order changes a genuine tie. Fail-closed corpus rejected.',acceptance='Use a separately preregistered original data-reader style symmetry operation on already settled genuine target arrays, preserving physical mask, outcome, target mass, ties and inverse mapping. Do not rerun selection or rewrite teacher labels; preserve original tie failure. Test actual budget-matched fresh learner on independent new full games. Never count the mirrored replay as an independent game or declare a general geometric theorem beyond checked states.')])
