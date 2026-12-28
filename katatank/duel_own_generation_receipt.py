"""Checks the new initializer's own searches, actual student sampling, and
independent responsive course. Report visit count, exposure and target mass separately."""
import math,json,collections
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
from katatank.duel_isolated_lineage_receipt import digest,match
SCHEMA='katatank-fresh-self-generated-student-v1'
def exposure(root,inputs,order):
 unique=collections.Counter();sample=collections.Counter();keys=set()
 for i,x in enumerate(inputs):
  p=inside(root,(x['folder'] if 'folder' in x else 'r71-new-search/game-'+str(i))+'/verified.npz');need(digest(p)==x['data_sha'],'data source changed');n=x['rows'];votes=numeric(p,'search_visits',(n,37),'<i4','i');policy=numeric(p,'target_normalized',(n,37),'<f8','d');mask=numeric(p,'legal',(n,37),'|b1','?');ii=[j for k,vs in order if k==i for j in vs];need(all(type(j)==int and 0<=j<n for j in ii),'foreign row');keys.update((i,j) for j in ii)
  for ids,c in ((range(n),unique),(ii,sample)):
   for j in ids:
    need(abs(sum(policy[j])-1)<1e-8 and all(x>=0 and (a or x==0) for a,x in zip(mask[j],policy[j])),'invalid soft target');pm=sum(z for k,z in enumerate(policy[j]) if is_fire(k));v=sum(z for k,z in enumerate(votes[j]) if is_fire(k));c['rows']+=1;c['allows_fire']+=any(z for k,z in enumerate(mask[j]) if is_fire(k));c['positive_visit_rows']+=v>0;c['positive_target_rows']+=pm>0;c['total_fire_policy_mass']+=pm
 return dict(unique=dict(unique),presentations=dict(sample),distinct_draws=len(keys))
def run(root,manifest,parent):
 root=Path(root).resolve();manifest=Path(manifest);m=read(manifest);need(m['schema']==SCHEMA and m['id']=='FirstTrueSelfGeneration' and m['parent_receipt_sha256']==parent,'basis');f={}
 for k,z in m['artifacts'].items():
  p=inside(root,z['file']);need(digest(p)==z['sha256'],'changed '+k);f[k]=p
 r=read(f['reg']);inputs=read(f['inputs']);fit=read(f['fit']);order=read(f['order']);ev=read(f['eval']);maps=read(f['maps']);search=read(f['search']);need(r['source']==fit['source']==ev['source'] and r['source']['dirty'] is False and fit['registration_sha']==ev['registration_sha']==digest(f['reg']) and fit['input_sha']==digest(f['inputs']) and fit['sample_order_sha']==digest(f['order']) and ev['fit_sha']==digest(f['fit']),'detached learner')
 need(fit['init_sha']==r['init_sha']==digest(f['init'])==search['checkpoint_sha'] and search['samples']==0 and r['seed']==711228 and fit['before']['raw']==search['model_fingerprint']==r['init_fingerprint'] and fit['before']['samples']==fit['before']['swa_count']==0 and fit['checkpoint_sha']==digest(f['child']) and fit['resume_equal'] is True,'not own starting model')
 need(digest(f['search'])==r['search_registration_sha'] and digest(f['search_report'])==r['search_artifact_sha'] and len(inputs)==len(r['train_sources'])==4 and all(all(m[k]==v for k,v in z.items()) for z,m in zip(r['train_sources'],inputs)),'wrong new sources')
 need(len(order)==len(fit['steps'])==r['steps']==402 and r['batch']==8 and all(s['step']==i+1 and s['rows']==z[1] and s['source_idx']==z[0] and len(z[1])==8 and 0<=z[0]<4 and s['metrics']['samples']==8*(i+1) and math.isfinite(s['metrics']['loss_sum']) and all(math.isfinite(v) for v in s['gradients'].values()) for i,(s,z) in enumerate(zip(fit['steps'],order))),'effective step budget')
 x=exposure(root,inputs,order);hist=exposure(root,read(f['old_inputs']),read(f['old_order']));need(x['distinct_draws']==fit['known_unique_rows']==x['unique']['rows'] and x['presentations']['rows']==fit['actual_samples']==fit['after']['samples'] and x['presentations']['positive_visit_rows']==fit['actual_fire_visit_samples'] and all(fit['before'][k]!=fit['after'][k] for k in ('optimizer','swa','raw')),'incomplete coverage/update')
 geo=[H(json.dumps(z['map'],sort_keys=True,separators=(',',':')).encode()) for z in maps];need(geo==r['test_maps']==[z['map_sha256'] for z in maps] and digest(f['maps'])==r['test_file_sha'] and len(set(geo))==8 and not set(geo)&({v['map_sha'] for v in inputs}|set(read(f['old_reg'])['new_maps'])|set(read(f['exclude'])['known_tokens'])),'repeated course')
 ck={'init':digest(f['init']),'trained':digest(f['child'])};groups=collections.defaultdict(collections.Counter);keys={};src=f['eval'].parent
 for g in ev['facts']:
  a=g['arm'];i=g['index'];s=g['seat'];k=(a,i,s);need(k not in keys and a in ck and i in range(8) and s in (0,1) and g['map']==geo[i] and g['game_seed']==maps[i]['seed'] and g['model_sha']==ck[a],'substituted game');name=f'{a}-{i}-{s}';t=src/(name+'-tape.json');u=src/(name+'-funnel.json');need(digest(t)==g['tape_sha'] and digest(u)==g['funnel_sha'],'wrong game bytes');q=match(g,read(u),read(t));keys[k]=dict(valid=q['valid'],score=g['score'],tape=g['tape_sha']);z=groups[a];z['attempts']+=1
  if q.pop('valid'):
   z['valid']+=1
   for n,v in q.items():z[n]+=v
  else:z['invalid']+=1
 need(len(keys)==32,'missing game');pairs=[(keys[('init',i,s)],keys[('trained',i,s)]) for i in range(8) for s in [0,1]];joint=[(a,b) for a,b in pairs if a['valid'] and b['valid']]
 return dict(schema='katatank-actual-own-generation-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=digest(manifest),facts=dict(child=ck['trained'],input_coverage=x,prior_matched_three_seed_training=hist,actual_steps=len(order),restored_swa_count=fit['after']['swa_count'],arms={k:dict(v) for k,v in groups.items()},paired=len(joint),same_tape=sum(a['tape']==b['tape'] for a,b in joint),paired_new_wins=sum(b['score']==100 and a['score']!=100 for a,b in joint)),scope='Own generated true search training and own responsive held-out games. All row exposures are per lineage, not independent games. Sum of normalized fire-label mass is not number of shots or gradients. No official deployment or true Baby result.',may_promote=False,open=[dict(id='MULTISTEP_ATTACK_VALUE_AND_TEACHER_STRENGTH',diagnosis='The fresh same-seed student truly trained on every row. The new curriculum included many legal no-fire rows, fewer effective positive fire presentations than historical weighting, and produced no early certificate or new wins on eight new maps.',acceptance='Compare shallow and deeper or higher-budget original search from the same fresh initialization in new pre-contact states. Pre-register source mix, held-out reactive teacher-vs-student controls and strict budgets. Quantify full support, effective target mass, approach action consequences and terminal wins; never label a teacher-only result as an autonomous student victory.')])
