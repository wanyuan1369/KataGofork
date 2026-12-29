"""Read-only continuation envelope for R203 course gate v1.
This authorizes no execution. Future report hashes must come from external
actual retrieval, not from a caller's proposed success; both gates are pinned.
"""
import argparse,json,hashlib,re
from pathlib import Path
APPEND='0826d13d29b580d23c8ee5f7e12745b4e897e9258ad5a18d9bc348a991b32bb4'
AGG='4786b4974c3d981b29e6bf8e4c8211c677ee5322f12f3bbc536eb07cc2cbadb5'
CHAIN='351a64e336f4e8821ce93f17d19100dd018d9a6202eff3f45b76d4d4d534446a'
ANCH32='820b77ed6a54fb1bd41dd6cb04b03924a04de9957da7eb53d1ef58ab07f716dc'
REG='462be8876a74fd2d9386d8e86b2951080ffa4ba2dc2aea10d649c506463d5ba8'
AUTH='96cf55527992ac29f714d3e4c2992b9d415ed6983ac85053a7c587c340605607'
A32='8bfd4aeeeb9e8cb61546c8299387a990330c12838b72987cfd86dd199e1e01e1'
C32='ef1e852e5b2468dba9d3dfcf1cb37d7e7da0d73da123f408d476d763be5c679a'
TH=dict(net_extra_clean_active=4,layouts=3,strong_extra_clean_active=1,positive_clean_fire_rows=32,positive_games=4,strict_preinjury_hits=8,own_reflection_injury=0,selected_unique_clean_fire_rows=16,selected_games=4,selected_strong_rows=4,selected_true_hit_roots=4)
def H(b):return hashlib.sha256(b).hexdigest()
def need(v,why):
 if not v:raise ValueError(why)
def load(p,pin):
 b=Path(p).read_bytes();need(H(b)==pin,'mismatched externally pinned SHA: '+str(p));return json.loads(b)
def roster(stage):return [f'g0-{stage}-{seat}-{op}-{mode}' for seat in (0,1) for op in ('old','strong') for mode in ('control','guide')]
def validsha(x):return isinstance(x,str) and re.fullmatch('[0-9a-f]{64}',x)
def derive(app,a,c,anchors,oldanchors,sha):
 need(app['schema']=='katatank-partial-recovery-append-v2' and app['auto_deploy'] is False and app['old_planner_replayed'] is False and app['old_index_modified'] is False and app['release']=='BLOCKED' and app['base']['records']==117 and app['historical_exact_recovered']==59 and app['historical_expected']==70 and app['historical_missing']==11,'old recovery scope')
 need(a['source_sha']==AGG and c['source_sha']==CHAIN and c['aggregate_sha']==sha['aggregate'] and c['anchors_sha']==sha['anchors'],'report/source cross-binding')
 need(a['schema']=='R203-automatic-teacher-aggregate-v1' and a['pins']['registration.json']==REG and a['pins']['authorization-g0.json']==AUTH and a['fixed_total_games']==48 and a['gate_thresholds_fixed']==TH,'fixed roster/gate')
 need(a['scope']=='True natural training teachers only; no held geometry, no deployment claim. Full gate only after all48 and all six independent verified archive proofs.' and c['scope']=='External anchors supplied independently, no physical birth re-simulation; exact externally bound independent birth claims checked against real emitted root and actual hit event. No writer or optimizer.','scope')
 f=a['facts'];need(a['writer_executed'] is False and a['optimizer_steps']==0 and f['writer_executed'] is False and f['optimizer_steps']==0,'writer/optimizer prohibited')
 stages=a['completed_stages'];cs=c['verified_stages'];n=len(stages)
 need(4<=n<=6 and len(cs)==n and a['actual_verified_games']==8*n and len(a['rows'])==8*n,'dual coverage')
 need(all(anchors.get(k)==v for k,v in oldanchors.items()) and set(anchors)=={str(i) for i in range(n)},'immutable external anchors')
 rowmap={r['key']:r for r in a['rows']};done=[k for i in range(n) for k in roster(i)]
 need(set(rowmap)==set(done) and len(rowmap)==len(a['rows']) and a['uncompleted_keys']==[k for i in range(n,6) for k in roster(i)],'exact roster coverage')
 for i,(s,t) in enumerate(zip(stages,cs)):
  an=anchors[str(i)];need(s['stage']==t['stage']==i and s['keys']==roster(i) and [g['key'] for g in t['games']]==roster(i),'stage roster/order')
  for k in ('report_sha','verified_sha','manifest_sha','approval_sha','library_id'):need(s[k]==t[k],'stage field mismatch: '+k)
  for k in ('report_sha','verified_sha','zip_sha','library_id','independent_library_id'):need(t[k]==an[k],'external anchor mismatch '+k)
  need(s['archive_sha']==s['retrieved_sha']==t['zip_sha'] and validsha(s['archive_sha']) and validsha(s['archive_proof_sha']),'retrieval chain')
  for g in t['games']:
   r=rowmap[g['key']];need(g['receipt_sha']==r['receipt_sha'] and g['rows']==len(r['row_ids']) and g['attributed_projectiles']==len(r['actual_hit_ids']),'independent actual game binding')
 complete=n==6
 need(f['complete'] is complete and c['complete'] is complete and f['status']==c['status'],'dual completeness/status')
 vals=dict(net_extra_clean_active=f['net_clean'],layouts=f['positive_layout_count'],strong_extra_clean_active=f['strong_net'],positive_clean_fire_rows=f['by_mode']['guide']['positive_clean_fire_rows'],positive_games=f['by_mode']['guide']['positive_clean_games'],strict_preinjury_hits=f['by_mode']['guide']['strict_preinjury_hit_roots'],own_reflection_injury=f['all_own_reflection_injury'])
 checks={k:(v==TH[k] if k=='own_reflection_injury' else v>=TH[k]) for k,v in vals.items()}
 need((f['final_teacher_checks']==checks and f['partial_threshold_indicators'] is None and f['status']==('PASS' if all(checks.values()) else 'FAIL')) if complete else (f['status']=='INCOMPLETE' and f['final_teacher_checks'] is None and f['partial_threshold_indicators']==checks),'numeric status consistent')
 if complete:need(not a['pending'] and not c['pending'],'completed has pending')
 else:need(a['pending'][0]['stage']==c['pending'][0]['stage']==n,'pending stage chain')
 if not complete:
  tasks=[dict(id=f'R203_STAGE_{n}_COMPLETE_ARCHIVE_INDEPENDENT_VERIFY',scope='next registered training course batch only',acceptance='Complete all eight preregistered games; exact archive upload and Library retrieval; independent stage check and externally supplied anchors before rerunning both frozen gates. No writer or training.')]
 elif f['status']=='FAIL':
  tasks=[dict(id='R203_DIAGNOSE_'+k.upper(),observed=v,required=TH[k],operator='==' if k=='own_reflection_injury' else '>=',acceptance='Explain actual failed criterion using verified course records and independent attribution. No threshold changes, blind fitting or strategy modification.') for k,v in vals.items() if not checks[k]]
 else:tasks=[dict(id='R203_WRITER_PREVIEW',acceptance='Separate actual writer gate with all four fixed selected-row thresholds, independent replay/validation and new parent fit approval; no optimizer execution or release.')]
 return dict(schema='katatank-R203-post-course-next-v1',historical_append_sha=APPEND,original_planner_recovered=False,scope='new nonpromoting post-course feedback only',status=f['status'],verified_games=8*n,fixed_total_games=48,facts=vals,checks=checks,open=tasks,artifacts=sha,auto_deploy=False,writer_authorized=False,optimizer_authorized=False,release='BLOCKED')
def run(root,aggregate,chain,anchors,agg_sha,chain_sha,anchors_sha):
 root=Path(root)
 for p,pin in [('r203-final-teacher-aggregate/aggregate.py',AGG),('r203-approval-chain-independent/check.py',CHAIN)]:need(H((root/p).read_bytes())==pin,'frozen gate source')
 app=load(root/'r202-reconstruction-audit-v2/RECOVERY-APPEND-V2.json',APPEND)
 old=load(root/'r203-approval-chain-independent/anchors-32.json',ANCH32)
 sha=dict(aggregate=agg_sha,chain=chain_sha,anchors=anchors_sha,aggregate_source=AGG,chain_source=CHAIN,append=APPEND,adapter=H(Path(__file__).read_bytes()))
 return derive(app,load(aggregate,agg_sha),load(chain,chain_sha),load(anchors,anchors_sha),old,sha)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for x in ('root','aggregate','chain','anchors','agg-sha','chain-sha','anchors-sha','out'):p.add_argument('--'+x,required=True)
 a=p.parse_args()
 r=run(a.root,a.aggregate,a.chain,a.anchors,a.agg_sha,a.chain_sha,a.anchors_sha)
 with open(a.out,'x') as f:json.dump(r,f,indent=2,sort_keys=True);f.write('\n')
