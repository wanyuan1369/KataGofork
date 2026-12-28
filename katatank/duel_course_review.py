"""A typed, repeatable post-run analyzer, not a code generator or release gate.
Receives immutable receipts from local original-game practice ONLY. A future
batch with the same schema can identify different blockers without code edits.
"""
import argparse,collections,hashlib,json,re
from pathlib import Path
ARMS=('base','pvt','sequence','teacher','forced-type-pvt','forced-type-sequence')
def H(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_bytes())
def need(v,why):
 if not v:raise ValueError(why)
def inside(root,ref):
 p=(root/ref).resolve()
 need(not Path(ref).is_absolute() and root in p.parents and p.is_file(),'invalid/missing artifact: '+str(ref));return p
def actions(s):
 out=[]
 def task(k,why,accept):out.append(dict(id=k,diagnosis=why,acceptance=accept))
 if s['teacher']['second_hit_games']>s['sequence']['second_hit_games']:task('SEQUENCE_TRANSFER','The teacher can obtain second hits; network imitation did not match autonomous heldout outcomes.','Require multiple independent generated maps and both seats with multiple distinct owned game hits on complete, valid pure-network games; teacher logits or its victories cannot count.')
 if s['pvt']['windows'] and not s['pvt']['requests']:task('ELIGIBLE_POLICY_FIRE','PVT creates eligible actions but never requests them.','Compare fire mass on actual allowed action sets, with dynamic positive and wait controls. Preserve policy outside certified states. Require actual emissions and opponent damage; attempts alone do not count.')
 if s['sequence']['windows']<s['pvt']['windows']:task('MOTION_REGRESSION','The sequence-trained network created fewer legal opportunities than its matched PVT control.','Keep the matched baseline. Check movement-only behavior in states that have no certified firing action before increasing imitation weight.')
 if s['forced-type-pvt']['windows']>s['pvt']['windows'] and not s['forced-type-pvt']['hits']:task('PREPARATION_NOT_SUFFICIENT','Changing only the initial chassis increased opportunities but did not produce a hit.','Separate actual autonomous chassis decisions, movement and conditional firing. Do not count forced-choice games as autonomous wins.')
 if any(z['self_hits'] for z in s.values()):task('SELF_HIT_REGRESSION','An independently identifiable self-damage event was recorded.','Diagnose the original game event. Do not promote or train from an unsafe positive label.')
 if not out:task('NEED_NATIVE_TEST','The named practice-specific failures did not trigger. This is not proof of ordinary strength.','Use exact frozen models on fresh normal native opposition, not the generated-course scores; retain all hard deadlines and invalid games.')
 return out
def derive(root,manifest,parent):
 root=Path(root).resolve();m=read(manifest)
 need(m['schema']=='katatank-own-course-six-arm-review-v1' and m['parent_receipt_sha256']==parent and re.fullmatch(r'[A-Za-z0-9-]{1,50}',m['id']),'wrong scope/basis')
 ent=m['artifacts'];paths={}
 for k,z in ent.items():
  p=inside(root,z['file']);need(H(p.read_bytes())==z['sha256'],'incorrect '+k);paths[k]=p
 course=read(paths['course']);fitp=read(paths['fit_plan']);main=read(paths['eval_plan']);inter=read(paths['chassis_plan']);z=read(paths['consolidated'])
 need(H(paths['course'].read_bytes())==z['course_plan_sha']==main['course_plan_sha']==fitp['course_plan_sha']==inter['course_plan_sha'],'course mismatch')
 need(set(z['holdout'])==set(ARMS) and main['indices']==inter['indices']==course['holdout_indices'] and main['seats']==inter['seats']==[0,1],'incompatible comparison')
 train={course['map_hashes'][i] for i in course['train_indices']};holdkeys={(i,course['map_hashes'][i],s) for i in course['holdout_indices'] for s in (0,1)}
 need(not train&{k[1] for k in holdkeys} and len(train)==len(course['train_indices']) and len(holdkeys)==2*len(course['holdout_indices']),'training/holdout overlap')
 A,B=[read(paths['fit_'+k]) for k in ('pvt','sequence')]
 need(A['base_sha']==B['base_sha']==fitp['base_sha'] and A['steps']==B['steps'] and A['steps']>0 and A['order']==B['order'] and A['consumed']==B['consumed'] and A['source_data']==B['source_data'] and A['source']==B['source'] and not A['source']['dirty'],'unmatched actual optimizer')
 for arm,f in [('pvt',A),('sequence',B)]:
  need(set(f['new_train_maps'])==train and f['candidate_sha']==z['fits'][arm]['model_sha']==H(paths['weights_'+arm].read_bytes()) and H(paths['fit_'+arm].read_bytes())==z['fits'][arm]['report_sha'],'checkpoint/training scope')
 need(z['main_eval_prereg_sha']==H(paths['eval_plan'].read_bytes()) and z['type_control_prereg_sha']==H(paths['chassis_plan'].read_bytes()) and inter['prior_main_prereg']==z['main_eval_prereg_sha'],'pre-registration')
 from katatank.duel_course_targets import check as check_targets
 teacher={(q['map'],q['seat']):q for q in z['teacher_games']};target_rows=set()
 for q in z['training_sources']:
  key=(q['map'],q['seat']);need(key not in target_rows and q['index'] in course['train_indices'] and q['map']==course['map_hashes'][q['index']],'unknown/duplicate training key');target_rows.add(key)
  npz=inside(root,q['npz_path']);tp=inside(root,teacher[key]['tape_path']);sr=npz.parent/'report.json';tr=tp.parent/'report.json'
  need(H(npz.read_bytes())==q['npz_sha'] and H(sr.read_bytes())==q['report_sha'] and q['report_sha'] in A['source_data'] and H(tp.read_bytes())==q['source_sha']==teacher[key]['tape_sha'] and H(tr.read_bytes())==teacher[key]['report_sha'] and teacher[key]['terminal_sha']==q['terminal'],'source trajectory/target binding')
  check_targets(npz,q['seat'],q['score'],q['rows'],fitp['root_visits'],q['prefix_rows'])
 need(target_rows==set(teacher)=={(k,s) for k in train for s in (0,1)},'incomplete training coverage')
 for f in z.get('failed_first_training',{}).values():need(H(inside(root,f['log']).read_bytes())==f['sha'] and f['optimizer_steps']==0,'lost original failed trial')
 facts={}
 for arm in ARMS:
  choice=arm.replace('forced-type-','');item=z['holdout'][arm];fp=inside(root,item['report_path']);raw=fp.read_bytes();need(H(raw)==item['report_sha'],'evaluation report mismatch')
  report=json.loads(raw);need(report['arm']==choice and report['prereg_sha']==(z['type_control_prereg_sha'] if arm.startswith('forced') else z['main_eval_prereg_sha']),'arm identity')
  if not arm.startswith('forced'):need(inter['observed_main_reports'][arm]==item['report_sha'],'post-hoc chassis comparison timing')
  counter=collections.Counter({k:0 for k in ('win','draw','loss','windows','requests','shots','hits','self_hits','second_hit_games')});observed=set()
  for r in report['facts']:
   i,s=r['index'],r['seat'];key=(i,r['map'],s);need(key in holdkeys and key not in observed,'duplicate/foreign case');observed.add(key)
   expected=main['arms'][choice] if choice!='teacher' else None
   need(r['arm']==choice and r['model_sha']==expected and not r['source']['dirty'],'actor misbound')
   need(r['outcome']=={0.:'loss',50.:'draw',100.:'win'}[r['score']],'score/outcome')
   path=fp.parent/(str(i)+'-'+str(s)+'.json');raw=path.read_bytes();need(H(raw)==r['tape_sha'],'trajectory bytes')
   tape=json.loads(raw);hh=hashlib.sha256()
   for tick,act in tape:hh.update(json.dumps(act,sort_keys=True,separators=(',',':')).encode()+b'\n')
   need(hh.hexdigest()==r['trace_sha'],'action trace')
   decision=r['decisions'];acts=dict(tape);need(all(bool(acts[v['tick']][s].get('fire',False))==v['own_fire_request'] and (not v['own_fire_request'] or v['legal_fire']) for v in decision),'actual chosen action differs')
   need(sum(v['legal_fire'] for v in decision)==len(r['windows']) and sum(v['actual_new'] for v in decision)==r['own_shots'],'actual opportunity or emission differs')
   hit={v['projectile_id'] for v in r['hits'] if v['owner']==s and v['victim']==1-s};need(len(hit)==len(r['hits']) and all(v['owner']==v['victim']==s for v in r['self_hits']),'hit attribution')
   counter[r['outcome']]+=1;counter.update(dict(windows=len(r['windows']),requests=sum(v['own_fire_request'] for v in decision),shots=r['own_shots'],hits=len(hit),self_hits=len(r['self_hits']),second_hit_games=int(len(hit)>=2)))
  need(observed==holdkeys and (counter['windows'],counter['shots'],counter['hits'],counter['self_hits'],counter['second_hit_games'])==(item['windows'],item['own_shots'],item['own_hits'],item['self_hits'],item['games_second_hit']),'incomplete scope or wrong aggregate');facts[arm]=dict(counter)
 return dict(schema='katatank-own-course-six-arm-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),scope='generated practice with own mobile rival, no Baby, normal or blind outcomes',optimizer_steps_each=A['steps'],sampled_rows_each=A['consumed'],open=actions(facts),facts=facts,new_games_from_reanalysis=0,may_promote=False)
if __name__=='__main__':
 arg=argparse.ArgumentParser();arg.add_argument('--private',required=True);arg.add_argument('--manifest',required=True);arg.add_argument('--parent',required=True);a=arg.parse_args();print(json.dumps(derive(a.private,Path(a.manifest),a.parent),indent=2))
