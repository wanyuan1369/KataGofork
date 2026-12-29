"""Actual equal-dose retention-window causal learner, not a deployment or strength gate."""
import json,math,zipfile,collections
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r197_generation_receipt import canon
from katatank.duel_r200_retention_prereg_receipt import run as pre
SCHEMA='katatank-r200-actual-retention-fixed-dose-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R200ActualRetentionFit' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 prereg=pre(root,f['prereg_manifest'],parent)
 a,pre0,v,r,p,e,i,o,op,old=(read(f[k])for k in ('admission','production_preflight','source_review','result','plan','exposures','independent','old_p2','old_p2_plan','old_p1'))
 c=i['actual_checkpoint']
 need(i['status']=='PASS_R200_FIXED_RETENTION_ACTUAL_P2R_EXTERNAL_ADMISSION' and i['source']['head']==a['learner_source']==pre0['source']==v['source']['head'] and i['retention_source_verdict_sha']==a['retention_independent_source_verdict_sha']==h('source_review') and i['retention_preflight_sha']==a['retention_preflight_sha']==h('production_preflight') and i['admission_sha']==e['admission_sha']==r['binding']['authorization_sha']==h('admission')==prereg['facts']['approved_training_sha'],'actual exact independently audited source and approved same-dose initial registration')
 need(h('parent_model')==r['parent_sha']==a['parent_sha']==old['candidate_sha']==o['parent_sha']==c['parent_sha'] and r['before']==c['before']==p['parent']==o['before']==old['after'] and h('old_model')==o['candidate_sha'] and h('candidate')==r['candidate_sha']==e['checkpoint_sha']==c['candidate_sha'] and h('candidate') not in (h('parent_model'),h('old_model')) and r['after']==c['after'] and r['next_producer_fp']==e['producer']==r['after']['swa_module']==c['producer_fp'],'same actual P1 state, separate actual compared P2 and new P2R weights')
 need(i['original_p2_report_sha']==h('old_p2') and i['original_report_sha']==e['report_sha']==h('result') and r['plan_sha']==e['plan_sha']==h('plan') and r['steps_sha']==h('steps') and e['preflight_sha']==h('production_preflight') and r['binding']==p['binding'] and r['status']=='RESEARCH_CHECKPOINT_NOT_STRENGTH_ACCEPTED','actual executed complete trace')
 full=p['whole_window_order'];sel=p['order'];before=r['before'];after=r['after'];binding=r['binding'];refs=[tuple(x)for x in full];chosen=[tuple(x)for x in sel]
 need(full==pre0['full_order'] and sel==pre0['selected_order']==full[:576] and len(set(refs))==len(refs)==2492 and len(set(chosen))==len(chosen)==576 and H(canon(full))==a['expected_full_window_sha'] and H(canon(sel))==binding['order_sha']==a['expected_selected_order_sha'] and p['window']['retention_variant']=='all-written-copies' and p['window']['shuffle_seed']==op['window']['shuffle_seed']==197321 and i['plan']['order_exact'] and i['plan']['all_step_order_exact'],'actual exact fixed all-window/order/seed dose')
 need(binding['planned_samples']==o['binding']['planned_samples']==576 and binding['credit_before']==o['binding']['credit_before']==1536 and binding['remaining_credit']==o['binding']['remaining_credit']==960 and binding['epoch_samples']==48 and binding['scale_cap']==1536 and binding['total_written_copies']==o['binding']['total_written_copies']==2492 and binding['writers']==o['binding']['writers']==pre0['all_writers'],'same actual unchanged optimizer credit, written data hash')
 # Compare all immutable writer bytes in the two actual fit archives, not only a self-declared SHA.
 seen=set();ref_to_row={}
 with zipfile.ZipFile(f['archive']) as z,zipfile.ZipFile(f['old_archive']) as zo:
  pref='r200-retention-fit/'
  for filename,k in [('report.json','result'),('plan.json','plan'),('admission.json','admission'),('steps.jsonl','steps'),('preflight.json','production_preflight'),('candidate.ckpt','candidate'),('writer-exposure-summary.json','exposures')]:
   need(H(z.read(pref+filename))==h(k),'actual archived '+k)
  for key,digest in binding['writers'].items():
   fn='writer-'+key.replace(':','-')+'.json';b=z.read(pref+fn);need(b==zo.read('r197-g1-learner/'+fn) and H(b)==digest,'identical reviewed writer bytes')
   q=json.loads(b)
   for row in q['records']:
    for rep in range(row['copy_count']):
     ref=(key,row['row'],rep);need(ref not in seen,'unique actual reference');seen.add(ref);ref_to_row[ref]=row['row_id']
  need(len(binding['writers'])==e['all_24_prior_writer_byte_identical']==i['plan']['all_24_prior_writer_byte_identical']==24 and seen==set(refs),'full all 24 exact available copy set')
 oldsel=[tuple(x)for x in op['order']];oldfirst=read(f['old_p1_plan']);first=[tuple(x)for x in oldfirst['order']]
 ids={ref_to_row[x]for x in chosen};oldids={ref_to_row[x]for x in first}
 need(len(ids)==576 and len(set(chosen)&set(oldsel))==e['p2_same_copy_overlap']==i['plan']['p2_overlap']==134 and len(ids&oldids)==e['cross_generation_reused_unique_rows']==i['plan']['cross_generation_overlap']==158 and len(ids|oldids)==e['combined_unique_rows']==i['plan']['combined_unique']==1042 and e['combined_exposures']==len(chosen)+len(first)==1200,'actual reused source exposures honestly counted')
 for k in e['stats']:
  d=e['stats'][k];j=i['plan']['stats'][k];need(set(d)==set(j) and all(abs(d[t]-j[t])<=1e-12 if t=='fire_target_mass' else d[t]==j[t]for t in d),'actual independent sample coverage '+k)
 need(e['prior_active_course']['selected']['rows']==12 and e['prior_active_course']['selected']['fire_visit_rows']==1 and e['prior_active_course']['selected']['fire_visits']==2 and len(i['plan']['active_winning_fire_rows'])==1,'real old active course retained')
 rr=i['plan']['active_winning_fire_rows'][0];need(rr['row_id']in ids and rr['points']==100 and rr['visits']==2 and rr['target']==10 and rr['tick']==464,'actual active row returned, not an invented opponent or reward label')
 steps=[json.loads(x)for x in f['steps'].read_bytes().splitlines()]
 need(len(steps)==o['steps']==r['steps']==c['optimizer_steps']==72 and after['samples']==o['after']['samples']==before['samples']+576==1248 and before['samples']==672 and after['swa_n']==o['after']['swa_n']==before['swa_n']+6==13 and after['swa_accum']==o['after']['swa_accum']==0,'same true actual synchronized original SGD and SWA counts')
 absent={k for k,v in c['first_gradient_norms_exact'].items()if v is None};need(len(absent)==12,'unused Go auxiliaries')
 for j,s in enumerate(steps):
  mm=s['metrics'];need(s['step']==j and [tuple(x)for x in s['refs']]==chosen[8*j:8*(j+1)] and mm['samples']==before['samples']+8*(j+1) and mm['lookahead_counter']==(j+1)%6 and all(math.isfinite(mm[k])for k in ('loss_sum','policy_loss_sum','value_loss_sum','td_loss_sum','r197_preclip_norm','r197_clip_cap')) and abs(mm['loss_sum']-(.93*mm['policy_loss_sum']+.6*mm['value_loss_sum']+.6*mm['td_loss_sum']))<1e-4 and set(s['gradient_norms'])==set(c['first_gradient_norms_exact']) and {k for k,x in s['gradient_norms'].items()if x is None}==absent and all(x is None or math.isfinite(x)for x in s['gradient_norms'].values()),'actual same original objective/Lookahead step and real chosen copies')
 need(steps[0]['gradient_norms']==c['first_gradient_norms_exact'] and steps[0]['metrics']['loss_sum']==c['first_loss'] and c['independent_optimizer_steps']==0 and all(c[k]['finite'] and c[k]['changed']>0 for k in ('raw','swa','momentum')),'true independent first gradient and complete verified tensor change, no full rerun claim')
 return dict(schema='katatank-r200-actual-retention-fit-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(actual_original_steps=72,immutable_writer_files=24,full_window=2492,short_window=616,selected_unique=576,old_p2_common=134,repeated_old_p1_exposures=158,combined_unique=1042,combined_exposures=1200,exposure_stats=e['stats'],old_active_row=rr,checkpoint_sha=h('candidate'),before=before,after=after,changed={k:c[k]for k in ('raw','swa','momentum')}),scope='Actual exact fixed same-dose independent retention counterfactual starting from SAME P1, identical source labels/writer/optimizer code, only all-window treatment. Independently reviewed real complete data and changed finite actual checkpoint, first gradient reproduction only. No games, no held geometry/data, no Baby in training. Strength not yet proved.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='Actual P2R learned same 576/72 dose with all-writer window and recovered one older active fire row; current total true fire visit rows 3, still very sparse. No causal gameplay result yet.',acceptance='Only after actual independently audited candidate, freeze P1/P2/P2R on separate prior opaque new eight ordinary maps × two seats × three models 48 fixed serial strict local100ms/20s, all invalids retained. No training on either held set. Compare strictly common pairs and true clean active wins, not just WDL or timeouts. No promotion/Baby without genuine evidence.')])
