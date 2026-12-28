"""Evidence-only closure: distinguish active wins by an offline teacher from its learner."""
from pathlib import Path
import json,collections,re
from katatank.duel_course_review import read,need,H,inside
SCHEMA='katatank-beam-transfer-v1'
def eventcount(obj,seat):
 mine=[z for z in obj['events'] if z['owner']==seat and z['victim']==1-seat];own=[z for z in obj['events'] if z['owner']==z['victim']==seat];other=[z for z in obj['events'] if z['owner']==z['victim']==1-seat]
 need(len({z['projectile_id'] for z in mine})==len(mine)==obj['hits'] and len(own)==obj['self_hits'] and len(other)==obj['enemy_self_hits'] and obj['shots']>=len(mine),'not distinct own outgoing game hits')
 return len(mine),len(own),len(other)
def transfer(probe,keys,identical):
 if all(identical) and not probe['changed_argmax']:return [dict(id='COURSE_TO_ACTION_MARGIN',diagnosis=f'Actual teacher produced qualifying active wins, but the first learner did not change any training argmax and all {len(keys)} heldout action tapes are identical to baseline.',acceptance='Preregister training/internal-evaluation whole geometry splits. Measure action margins, rare legal action classes, actual argmax and autonomous full-game emissions before opening entirely new heldout geometries. Keep training caps and failed candidates.')]
 return [dict(id='HOLDOUT_AND_ORDINARY_TRANSFER',diagnosis='Course behavior changed or lacked a complete identical comparator; no promotion may follow from training alone.',acceptance='Require independent responsive new own practice before testing a preregistered ordinary 2P native schedule; preserve deadlines, self damage and all opens.')]
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(manifest);need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch(r'[A-Za-z0-9-]{1,50}',m['id']),'wrong schema/basis');p={}
 for k,x in m['artifacts'].items():
  p[k]=inside(root,x['file']);need(H(p[k].read_bytes())==x['sha256'],'corrupt '+k)
 reg,course,fit,hold,hres,summary,probe=(read(p[n]) for n in ('reg','course','fit','hold','hres','summary','probe'));need(len(reg['train'])==4 and len(reg['holdout'])==2 and len(set(reg['train']+reg['holdout']))==6,'duplicate train or reused evaluation map')
 need(fit['registration_sha']==course['registration_sha']==hold['course_registration_sha']==H(p['reg'].read_bytes()) and fit['course_report_sha']==H(p['course'].read_bytes()) and fit['course_data_sha']==H(p['npz'].read_bytes()) and hold['candidate_sha']==fit['candidate_sha']==H(p['child'].read_bytes()) and hold['base_sha']==reg['base_sha']==H(p['base'].read_bytes()) and not fit['holdout_accessed'] and fit['before']!=fit['after'],'wrong fit/weight sources')
 cnt=collections.Counter();HIT=0;accepted=0;teacherwins=0;rootcount=nodes=0
 for entry in course['facts']:
  i,s=entry['index'],entry['seat'];key=f'{i}-{s}-';ob=read(p[key+'report']);need(H(p[key+'report'].read_bytes())==entry['report_sha'] and (i,s,reg['train'][i])==(ob['index'],ob['seat'],ob['map']),'training field mismatched')
  for arm in ('baseline','teacher'):
   g=ob[arm];need(H(p[key+arm].read_bytes())==g['tape_sha'] and len(g['terminal'])==64,'bad sequence');eh,sh,osh=eventcount(g,s);cnt[(arm,str(g['score']))]+=1
   if arm=='teacher':
    HIT+=eh;tree=read(p[key+'tree']);need(H(p[key+'tree'].read_bytes())==g['tree_sha'],'bad tree');rootcount+=len(tree);nodes+=sum(len(layer) for t in tree for layer in t['all_layers'])
    if g['score']==100:need(eh>0 and sh==0 and osh==0 and g['storm']==0,'inactive or self-inflicted teacher victory');teacherwins+=1
  need(not ob['positive'] or ob['accepted_rows']>0 and ob['teacher']['hits']>ob['baseline']['hits'] and ob['teacher']['score']>=ob['baseline']['score'],'unattributable positive');accepted+=ob['accepted_rows']
 need(accepted==course['support']['rows']==summary['training_positive']['rows'] and rootcount==summary['teacher_search_roots'] and nodes==summary['teacher_expanded_node_records'] and H(p['probe'].read_bytes())==summary['train_probe_sha'] and summary['promote'] is False,'summary mismatch')
 hd={};scores=collections.Counter()
 for z in hres['facts']:
  k=(z['map'],z['seat']);arm=z['arm'];i=reg['holdout'].index(k[0])+4;name=f'h-{arm}-{i}-{k[1]}';need(z['source_model_sha']==(hold['base_sha'] if arm=='baseline' else hold['candidate_sha']) and H(p[name].read_bytes())==z['tape_sha'],'holdout wrong weights/tape');eventcount(z,k[1]);scores[(arm,str(z['score']))]+=1;need((k,arm) not in hd,'duplicate heldout record');hd[k,arm]=(z['tape_sha'],z['terminal'])
 keys={(g,s) for g in reg['holdout'] for s in (0,1)};need(len(hd)==2*len(keys) and len(hres['facts'])==len(hd),'incomplete heldout');same=[hd[k,'baseline']==hd[k,'candidate'] for k in sorted(keys)]
 need(probe==summary['train_probe'] or probe.get('base')==summary['train_probe']['base'] and probe.get('candidate')==summary['train_probe']['candidate'] and probe.get('changed_argmax')==summary['train_probe']['changed_argmax'],'incorrect probe')
 facts=dict(train_pairs=sum(1 for a in course['facts']),teacher_wins=teacherwins,teacher_outgoing_distinct_hits=HIT,qualifying_executed_actions=accepted,teacher_roots=rootcount,tree_child_records=nodes,learned_samples=fit['final_samples']-fit['initial_samples'],heldout_score_by_arm={a:dict((k,v) for (who,k),v in scores.items() if who==a) for a in ('baseline','candidate')},heldout_identical_tapes=sum(same),train_argmax_changed=summary['train_probe']['changed_argmax'])
 return dict(schema='katatank-beam-transfer-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),scope='Own generated curriculum, two effective relative start styles, responsive self-authored rival: not an ordinary native Baby result.',facts=facts,open=transfer(summary['train_probe'],keys,same),may_promote=False)
