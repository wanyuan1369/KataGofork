"""Independently rerun finite response-conditional search, not game strength."""
import collections,gzip,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
SCHEMA='katatank-r140-finite-root-search-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();m=read(Path(manifest));need(m['schema']==SCHEMA and m['id']=='R140FiniteSearchCoverage' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 r=read(f['registration']);z=read(f['summary']);a=read(f['independent']);need(not r['source']['dirty'] and a['source']==r['source'] and a['registration_sha']==h('registration') and r['r138_registration_sha']==h('avoid_reg') and r['r138_roots_sha']==h('avoid_roots'),'fixed actual historical roots and frozen source')
 I={(x['mode'],x['root']):x for x in a['results']};need(len(I)==len(a['results'])==12,'12 independent full reruns')
 facts={};seen=set();S={p['root']['id']:p for p in r['roots']}
 for mode,budget in [('8',8),('16',16),('coverage16',16)]:
  c=collections.Counter();part=z['summary'][mode];need(len(part['facts'])==4,'full fixed four keys')
  for q in part['facts']:
   key=(mode,q['root']);need(key in I and key not in seen,'actual unique search key');seen.add(key);y=I[key];p=next(f['registration'].parent.glob(f"part*-{mode}/{q['root']}.json.gz"));need(H(p.read_bytes())==q['artifact_sha']==y['artifact_sha'],'same actual search proof file')
   x=json.loads(gzip.decompress(p.read_bytes()));h0=x['hero'];raw=x['visit_rows'][h0];safe=set(x['proof_safe']);legal=x['legal']
   need(x['root']==q['root'] and x['mode']==mode and x['budget']==q['budget']==y['visits']==budget and x['before_sha']==S[x['root']]['root']['native_sha'] and x['model']==r['checkpoint_fp'] and len(raw)==37 and all(v>=0 and (legal[i] or v==0) for i,v in enumerate(raw)) and sum(raw)==len(x['per_visit'])==budget and sum(v for _,v in x['root_joint_visits'])==budget,'actual legal single hero visits')
   z0=collections.Counter();
   for pair,count in x['root_joint_visits']:z0[pair[h0]]+=count
   need(all(raw[i]==z0[i] for i in range(37)) and len(x['edges'])==y['expanded_edges'] and len(x['offers'])==y['offers'],'true joint search edge counts, no enemy invented label')
   b=sum(raw[i]>0 for i in safe);v=sum(raw[i] for i in safe);need(b==x['safe_seen']==q['safe_seen']==y['safe_seen'] and v==x['safe_visit_total']==q['safe_visit_total']==y['safe_visits'] and x['chosen_safe']==q['chosen_safe']==y['actual_safe'] and x['after_sha']==y['chosen_after_sha'] and x['hp_after']==y['chosen_hp'] and not x['next_window'] and not y['next_window'],'physical chosen actual finite successor and independent coverage')
   need(q['greedy_Q_safe']==y['greedy_Q_safe'] and q['best_behavior_argmax_safe']==y['greedy_weight_safe'],'counterfactual argmax/greedy, not actually played in this experiment')
   c.update(roots=1,visits=budget,safe_seen=b,safe_visits=v,safe_total=len(safe),actual_safe=int(x['chosen_safe']),greedy_weight_safe=int(y['greedy_weight_safe']),greedy_Q_safe=int(y['greedy_Q_safe']),edges=len(x['edges']),offers=len(x['offers']),over100=int(x['search_ms']>100),next_window=int(x['next_window']))
  need(c['safe_seen']==part['safe_coverage']==a['summary'][mode]['safe_seen'] and c['safe_visits']==part['true_safe_visits']==a['summary'][mode]['safe_visits'] and c['actual_safe']==part['actual_safe']==a['summary'][mode]['actual_safe'],'recomputed arm summary')
  facts[mode]=dict(c)
 need(len(seen)==12 and [facts[x]['safe_seen'] for x in ('8','16','coverage16')]==[6,16,36] and [facts[x]['safe_visits'] for x in ('8','16','coverage16')]==[12,33,39] and [facts[x]['actual_safe'] for x in ('8','16','coverage16')]==[1,1,2] and sum(x['edges'] for x in facts.values())==147 and sum(x['offers'] for x in facts.values())==54,'all fixed results')
 return dict(schema='katatank-r140-finite-root-search-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(Path(manifest).read_bytes()),facts=dict(arms=facts,full_independent_reruns=12,new_games=0),scope='Actual 12 original C response-conditioned MCTS reruns at 4 historical damage roots. Fixed budgets8/16 and explicit experimental root coverage16, original target/behavior math; 160 visits/147 edges/54 actual opponent offers. Actual sampled safe choices 1/4→1/4→2/4; greedy backed Q on all 12 is prediction only, no demonstrated future fire window. No new terminal training, Baby or deployment.',may_promote=False,open=[dict(id='FIRST_DAMAGE',diagnosis='One-visit coverage forces all36/36 known finite safe actions across four genuine first injury roots, raising safe visits12/32→33/64→39/64, but actual original behavior stays1/4,1/4,2/4 safe. Highest visited backed Q is retrospectively safe12/12 (not rolled here). No next fire windows.',acceptance='Actually execute fixed deterministic behavior alternatives in original C, then full natural conditioned games with all PVT/TD, clocks and first injury plus actual active hits/wins; no greedy prediction as game result.')])
