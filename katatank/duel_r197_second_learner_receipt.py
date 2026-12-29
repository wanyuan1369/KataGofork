"""Actual second-generation continuous original-PVT learner; typed provenance remains nonpromoting."""
import json,math,zipfile,collections
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r197_generation_receipt import run as natural,canon
from katatank.duel_r197_learner_receipt import run as first
SCHEMA='katatank-r197-actual-g1-learner-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R197ActualG1Learner' and m['parent_receipt_sha256']==parent,'basis')
 f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 x=first(root,f['first_manifest'],parent);g=natural(root,f['second_generation_receipt_manifest'],parent);a,r,p,e,i,old,old_ind,old_plan,old_a=(read(f[k])for k in ('admission','result','plan','exposures','independent','old_result','old_independent','old_plan','old_admission'));c=i['actual_checkpoint']
 need(i['status']=='PASS_FIXED_G1_COMPLETE_24_ACTUAL_CLI_EXTERNAL_ADMISSION' and a['scope']=='R197-natural-pvt-writer-v1' and a['approved'] is True and a['generation']==1 and a['learner_source']==old_a['learner_source']==i['source']['head']==old_ind['source']['head'] and a['independent_writer_verdict_sha']==old_a['independent_writer_verdict_sha'] and i['previous_learner_independent_sha']==a['previous_learner_independent_sha']==h('old_independent') and a['previous_learner_report_sha']==h('old_result'),'actual same source, prior real independent approval and external current authorization')
 need(h('parent_model')==r['parent_sha']==a['parent_sha']==old['candidate_sha']==x['facts']['checkpoint_sha']==c['parent_sha'] and h('candidate')==r['candidate_sha']==c['candidate_sha']==e['checkpoint_sha'] and h('parent_model')!=h('candidate') and r['before']==p['parent']==c['before']==old['after'] and r['after']==c['after'] and c['producer_fp']==r['next_producer_fp']==e['producer']==r['after']['swa_module'],'true actual optimizer/SWA successor lineage, not merely new raw')
 need(i['original_report_sha']==e['report_sha']==h('result') and i['admission_sha']==e['admission_sha']==r['binding']['authorization_sha']==h('admission') and r['plan_sha']==e['plan_sha']==h('plan') and r['steps_sha']==h('steps') and p['binding']==r['binding'] and r['status']=='RESEARCH_CHECKPOINT_NOT_STRENGTH_ACCEPTED' and a['generations'][0]==old_a['generations'][0],'exact actual learning execution and unchanged original G0 admission')
 aa=a['generations'];need(len(aa)==2 and len(i['generation_reviews'])==2 and g['facts']['registered']==12 and g['facts']['producer']['model_fp']==old['next_producer_fp'],'actual 12 independently verified P1-produced G1 plus previous G0')
 allrefs=[];byfile=[];rawids=set();refsrows={};writers={z['key']:z for z in i['facts']};Z=collections.Counter();g0old=0
 with zipfile.ZipFile(f['learner_archive']) as z,zipfile.ZipFile(f['old_learner_archive']) as z0:
  pref='r197-g1-learner/'
  for filename,k in [('report.json','result'),('plan.json','plan'),('admission.json','admission'),('steps.jsonl','steps'),('generation-manifest.json','generation1'),('generation0-manifest.json','generation0'),('candidate.ckpt','candidate'),('writer-exposure-summary.json','exposures')]:
   need(H(z.read(pref+filename))==h(k),'archived actual '+filename)
  for gen in (0,1):
   gm=read(f[f'generation{gen}']);ind=read(f[f'generation_review{gen}']);src=aa[gen];items=gm['games']
   need(ind['independent_pass'] and src['independent_pass'] and ind['manifest_sha']==src['manifest_sha']==i['generation_reviews'][gen]['manifest_sha']==h(f'generation{gen}') and src['review_sha']==i['generation_reviews'][gen]['review_sha']==h(f'generation_review{gen}') and len(items)==12 and ind['approved_receipts']==src['approved_receipts']=={q['game_key']:q['receipt_sha'] for q in items},'both immutable reviewed twelve-game rosters')
   with zipfile.ZipFile(f[f'generation_archive{gen}']) as gz:
    for it in items:
     tag=it['game_key'];key=f'{gen}:{tag}';rb=gz.read(f'r197-generation/g{gen}/{tag}/receipt.json');rr=json.loads(rb);need(H(rb)==it['receipt_sha'],'actual original natural source receipt')
     fn='writer-'+key.replace(':','-')+'.json';b=z.read(pref+fn);ds=json.loads(b);ii=writers[key]
     need(H(b)==r['binding']['writers'][key]==p['window']['all_writers'][key]==ii['writer_sha'] and ds['generation']==gen and ds['game_key']==tag and ds['source_receipt']==it['receipt_sha']==ii['receipt_sha'] and len(ds['records'])==it['rows']==ii['n'],'actual writer exact source hash')
     if gen==0:
      need(b==z0.read('r197-g0-learner/'+fn) and H(b)==old['binding']['writers'][key],'all previous written rows must be byte-identical, no relabeling')
      g0old+=1
     refs=[];seen=set();unique=0
     for w in ds['records']:
      j=w['row'];rid=w['row_id'];n=w['copy_count'];u=w['unrounded'];draw=w['draw']
      need(type(j)is int and 0<=j<len(rr['row_ids']) and j not in seen and rid==rr['row_ids'][j] and rid not in rawids and type(n)is int and n>=0 and math.isfinite(u) and u>=0 and 0<=draw<1 and n==math.floor(u)+int(draw<u-math.floor(u)) and w['base']in (0.,1.) and all(math.isfinite(w[k])for k in ('policy_kl','value_kl')),'actual ordered canonical row identity and stochastic copy, no duplicates')
      seen.add(j);rawids.add(rid);unique+=n>0;Z.update(raw=1,zero_pos=int(w['base']==0 and u>0),zero_written=n*int(w['base']==0),written=n,**{f'g{gen}_written':n})
      if gen==1:Z.update(new_zero_pos=int(w['base']==0 and u>0),new_zero_written=n*int(w['base']==0))
      for rep in range(n):
       ref=(key,j,rep);refs.append(ref);refsrows[ref]=rid
     need(len(refs)==ii['copies'] and unique==ii['unique'],'actual writer copy and unique totals')
     allrefs.extend(refs);byfile.append((key,refs))
 need(len(writers)==24 and g0old==e['g0_writer_byte_identical']==i['plan']['g0_writer_byte_identical']==12 and len(rawids)==Z['raw']==i['arithmetic']['raw_rows']==i['arithmetic']['unique_rows'] and Z['zero_pos']==e['zero_base_positive_rows']==i['arithmetic']['zero_base_positive'] and Z['zero_written']==e['zero_base_written_copies']==i['arithmetic']['zero_base_written'] and Z['new_zero_pos']==e['new_zero_base_positive_rows'] and Z['new_zero_written']==e['new_zero_base_written_copies'] and i['arithmetic']['draws_and_copies_exact'] is True,'actual 24 reviewed natural files and exact prior/new surprise writes')
 full=p['window'];binding=r['binding'];total=len(allrefs);new=Z['g1_written']
 need(total==Z['written']==full['written_copies']==binding['total_written_copies'] and new==full['new_copies'] and Z['g0_written']==old['binding']['total_written_copies'] and len({refsrows[v]for v in allrefs})==binding['unique_written']==full['unique_written'],'actual monotone written-copy chain')
 picked=[];files=[]
 for key,rs in reversed(byfile):
  files.append(key);picked+=rs
  if len(picked)>=full['target_window']:break
 order=[tuple(v)for v in p['whole_window_order']];sel=[tuple(v)for v in p['order']];n=len(sel);prior=[tuple(v)for v in old_plan['order']]
 need(full['target_window']==i['plan']['window_target'] and len(order)==len(picked)==full['actual_whole_file_window']==i['plan']['window'] and len(set(order))==len(order) and set(order)==set(picked) and files==full['picked_files'] and sel==order[:n] and H(canon(p['order']))==binding['order_sha'] and i['plan']['order_exact'] is True and i['plan']['all_step_order_exact'] is True,'true original newest-file window and exact verified shuffle')
 select_ids={refsrows[v]for v in sel};prev_ids={refsrows[v]for v in prior};cross=select_ids&prev_ids
 need(len(cross)==e['cross_generation_reused_unique_rows']==i['plan']['cross_generation_overlap'] and len(set(sel)&set(prior))==e['cross_generation_reused_copy_count'] and len(select_ids|prev_ids)==e['combined_unique_rows']==i['plan']['combined_unique'] and len(prior)+len(sel)==e['combined_exposures'],'actual cross-generation exposure identity')
 credit=min(1536,old['binding']['remaining_credit']+8*new)
 need(old['binding']['remaining_credit']==i['plan']['inherited_credit'] and credit==binding['credit_before']==i['plan']['credit'] and n==((min(len(order),1536,credit)//48)*48)==binding['planned_samples']==i['plan']['selected'] and credit-n==binding['remaining_credit']==i['plan']['remaining'] and len(select_ids)==full['selected_unique']==e['stats']['selected']['unique'],'real inherited credit and synchronized epochs')
 for k in ('raw','written','window','selected','g1_raw','g1_written','g1_window','g1_selected'):
  v=e['stats'][k];z=i['plan']['stats'][k];need(set(v)==set(z) and all(abs(v[j]-z[j])<=1e-12 if j=='fire_target_mass' else v[j]==z[j] for j in v),'independent actual exposure count '+k)
 steps=[json.loads(y)for y in f['steps'].read_bytes().splitlines()];before=r['before'];after=r['after']
 need(len(steps)==r['steps']==c['optimizer_steps']==n//8 and after['samples']==before['samples']+n==binding['samples']==e['last_samples'] and before['swa_n']==old['after']['swa_n'] and after['swa_n']==before['swa_n']+(before['swa_accum']+n)//96 and after['swa_accum']==(before['swa_accum']+n)%96,'true inherited sample/SWA counters')
 absent={k for k,v in c['first_gradient_norms_exact'].items()if v is None};need(len(absent)==12 and all(k.startswith('value_head.')for k in absent),'explicit unused Go auxiliary gradients')
 for j,s in enumerate(steps):
  mm=s['metrics']
  need(s['step']==j and [tuple(v)for v in s['refs']]==sel[8*j:8*(j+1)] and mm['samples']==before['samples']+8*(j+1) and mm['lookahead_counter']==(j+1)%6 and all(math.isfinite(mm[k])for k in ('loss_sum','policy_loss_sum','value_loss_sum','td_loss_sum','r197_preclip_norm','r197_clip_cap')) and abs(mm['loss_sum']-(.93*mm['policy_loss_sum']+.6*mm['value_loss_sum']+.6*mm['td_loss_sum']))<1e-4 and set(s['gradient_norms'])==set(c['first_gradient_norms_exact']) and {k for k,v in s['gradient_norms'].items()if v is None}==absent and all(v is None or math.isfinite(v)for v in s['gradient_norms'].values()),'real original optimizer step and metrics')
 need(steps[0]['gradient_norms']==c['first_gradient_norms_exact'] and steps[0]['metrics']['loss_sum']==c['first_loss'] and c['independent_optimizer_steps']==0 and all(c[k]['finite'] and c[k]['changed']>0 for k in ('raw','swa','momentum')),'actual independent first gradient and complete stored trace/checkpoint, not 72-step retrain')
 return dict(schema='katatank-r197-actual-g1-learner-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(registered_natural=24,raw_unique=len(rawids),written_copies=total,new_written=new,g0_writer_identical=g0old,previous_credit=old['binding']['remaining_credit'],credit=credit,target_window=full['target_window'],window=len(order),selected=n,selected_unique=len(select_ids),combined_unique=len(select_ids|prev_ids),cross_generation_overlap=len(cross),remaining_credit=binding['remaining_credit'],steps=len(steps),before=before,after=after,checkpoint_sha=h('candidate'),changed={k:c[k]for k in ('raw','swa','momentum')},exposure_stats=e['stats']),scope='True all24 independently reviewed complete own natural generation data; actual P0→P1→P2 learning chain, prior writer byte continuity, original surprise/whole-window scaled credit, real optimizer/SWA. Independent first gradient only, actual full stored traces and tensors, external admission trustworthy scope. No evidence of strength improvement implied by learning. Formal paired ordinary held-out strict eval and Baby not yet credited.',may_promote=False,open=[dict(id='ORIGINAL_LIVE_GENERATION_LEARNING',diagnosis='Actual two-generation variable-cap original writer and continuing PVT learner achieved verified P2. G1 own raw 0/8, with zero own shots; maps/seeds differ by generation. Only 3 actual fire-visit rows in second-generation learning selection. Cannot infer improvement from optimizer or curriculum.',acceptance='Freeze P0/P1/P2 exact evaluated raw/SWA identities and pre-registered sealed ordinary cohort, use independent evaluator serial strict100ms/20s, report all 24 keys and timing/invalids, original C and ownership of damage. Do not train on held cohort; no promotion without genuine valid net active evidence or claim of Baby strength.')])
