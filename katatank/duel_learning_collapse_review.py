"""Fact intake for full-checkpoint replay plus a preregistered multiple-seed comparison.
No training action, source execution or game outcome inferred here.
"""
import json,re
from pathlib import Path
from katatank.duel_course_review import H,read,need,inside
SCHEMA='katatank-training-history-and-multiseed-v1'
def collapse(seq):
 need(bool(seq) and [s for s,a in seq]==sorted({s for s,a in seq}),'missing or duplicate observations')
 def flag(a):
  need(len(a)==8 and all(isinstance(v,int) and v>=0 for v in a),'invalid activations');return a[5]>0 and sum(x>0 for x in a)==1
 bits=[flag(a) for s,a in seq]
 if not any(bits):return dict(first=None,sustained_through_final=None)
 return dict(first=seq[bits.index(True)][0],sustained_through_final=seq[1+max((i for i,v in enumerate(bits) if not v),default=-1)][0] if bits[-1] else None)
def run(root,manifest,parent):
 m=read(manifest);need(m['schema']==SCHEMA and m['parent_receipt_sha256']==parent and re.fullmatch(r'[A-Za-z0-9-]{1,50}',m['id']),'schema/basis');p={}
 for k,a in m['artifacts'].items():
  v=inside(root,a['file']);need(H(v.read_bytes())==a['sha256'],'modified '+k);p[k]=v
 need({'teacher','teacher_report','replayed','replayed_report','verdict','activation','fit_course','multi','prereg'}<=set(p),'missing evidence');v=read(p['verdict']);old=read(p['teacher_report']);new=read(p['replayed_report'])
 need(H(p['teacher'].read_bytes())==v['original_sha']==v['new_sha']==H(p['replayed'].read_bytes()) and H(p['activation'].read_bytes())==v['activation_sha'] and H(p['teacher_report'].read_bytes())==v['old_report_sha'] and H(p['fit_course'].read_bytes())==v['probe_sha'],'historical identity')
 need(all(v.get(k) is True for k in ('model_tensor_exact','optimizer_tensor_exact','swa_tensor_exact','losses_exact','root_indices_exact','own_indices_exact','latency_indices_exact')) and v['old_samples']==v['new_samples']==5760,'not actual historical weights')
 for k in ('loss_sums','actual_root_sample_indices','actual_own_indices','actual_latency_indices'):need(old[k]==new[k] and len(new[k])==720,'step inputs/loss mismatch')
 records=read(p['activation']);need([r['step'] for r in records]==list(range(721)),'incomplete raw timeline');raw=collapse([(r['step'],r['raw']['positive']) for r in records]);swa=collapse([(r['step'],r['swa']['positive']) for r in records if 'swa' in r]);need(raw=={'first':575,'sustained_through_final':708} and swa['sustained_through_final']==684,'changed historical fact')
 reg=read(p['prereg']);rep=read(p['multi']);need(reg['source']==rep['source'] and reg['source']['dirty'] is False and rep['registration_sha']==H(p['prereg'].read_bytes()) and reg['course_sha']==v['probe_sha'] and reg['steps_each']==144 and reg['batch_size']==8,'experiment basis')
 ids={(mode,s) for mode in ('continued','fresh') for s in (617,122803,671228)};need(len(rep['models'])==len(ids) and {(r['mode'],r['seed']) for r in rep['models']}==ids,'incomplete preregistration')
 stats={};expected=set(('teacher','teacher_report','replayed','replayed_report','verdict','activation','fit_course','multi','prereg'))
 for r in rep['models']:
  mode=r['mode'];name=mode+'-'+str(r['seed']);k=lambda suffix:name+'_'+suffix;expected.update(k(s) for s in ('steps','weights','report'));steps=[json.loads(x) for x in p[k('steps')].read_bytes().splitlines()]
  need(read(p[k('report')])==r and r['checkpoint_sha']==H(p[k('weights')].read_bytes()) and r['full_resume_verified'] and len(steps)==144 and [z['step'] for z in steps]==list(range(1,145)) and [z['samples'] for z in steps]==[r['initial_samples']+8*i for i in range(1,145)] and r['final_samples']==r['initial_samples']+1152,'weight/step binding')
  need(all(len(z['positive'])==6 and len(z['negative'])==2 for z in steps) and len({i for z in steps for i in z['positive']})==r['used_train_positive']==61 and len({i for z in steps for i in z['negative']})==r['used_train_negative']==71,'sample coverage')
  mtr=r['final']['probe']['inner'];act=r['final']['activation']['historical_inner'];tr=r['final']['activation']['train']
  need(sum(x['correct'] for x in mtr['by_action'].values())==mtr['target_correct'] and sum(x['n'] for x in mtr['by_action'].values())==mtr['n']==act['rows']==61,'action counts')
  passed=mtr['target_correct']*2>=61 and mtr['fire_correct']>=2 and mtr['mean_positive_value']>mtr['mean_negative_value'] and tr['rank']>1 and act['rank']>1
  need(r['passed']==passed,'incorrect gate');stats[name]=dict(correct=mtr['target_correct'],total=61,correct_fire=mtr['fire_correct'],target_fire=mtr['fire_n'],inner_rank=act['rank'],positive=act['active_state_count'],matched_coverage=True,passed=passed)
 need(expected==set(p) and not rep['all_pass'] and not rep['holdout_opened'] and not all(stats['fresh-'+str(s)]['passed'] for s in reg['seeds']),'unexpected promotion')
 tasks=[dict(id='SOURCE_OF_COLLAPSED_HEAD',diagnosis='The original 720-step run is reproduced byte-identically. A single own-cell channel on 61 tracked states first occurred at step 575, reverted, then persisted from raw step 708 / SWA step 684 through the recorded end. Time localization alone is not causal or population-wide.',acceptance='Use paired runner state at the transition, retain training sampling and actual C course and measure per-source contributions and followup on additional geometry.'),dict(id='WHOLE_MAP_MULTISEED_TRANSFER',diagnosis='Three independent fresh learners retained informative channels but missed the registered classification gate. Continuing the single-ray model on the same course caused full silence for these 61 rows.',acceptance='Use paired multi-seed old vs mixed diverse own training geometry and track complete heldout games under preregistration; keep all failures and never infer native success from label matching.')]
 return dict(schema='katatank-historical-learning-receipt-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),scope='historical checkpoint and train/internal course rows; no blind or new Baby result',facts=dict(reproduced_sha=v['new_sha'],training_steps=720,raw=raw,swa=swa,multiseed_steps=144*6,models=stats),open=tasks,may_promote=False)
