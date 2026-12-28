"""Matched original fresh student transfer, actual one-seat teacher targets only."""
import collections,math,json
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r75-matched-student-transfer-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R75ConditionalMatchedStudents' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m)
 c=read(f['corpus']);actual=read(f['verified']);s=read(f['summary']);r=read(f['reg']);maps=read(f['maps']);ro=read(f['roster']);ev=read(f['evalsum'])
 sha=lambda n:H(f[n].read_bytes());need(sha('corpus')==s['corpus_sha']==r['corpus_sha']==ro['corpus_sha']=='22980f4d6dd3ec25556b95f920f87a4ae48677b21ee37e265a288662bd37491d' and sha('verified')==s['verified_corpus_sha'] and sha('roster')==s['roster_sha']==ev['roster_sha'] and sha('reg')==ev['registration_sha'] and sha('maps')==r['test_map_sha'] and sha('evalsum')==s['eval_summary_sha'],'detached training/eval')
 need(c['training_only'] is True and c['complete_corpus'] is True and c['original_search_promotion_gate'] is s['original_search_promotion_gate'] is False and c['conditional_data_schema']=='katatank-r75-conditional-pvt-v1' and c['conditional_source']=='conditional_responsive_marginal_search' and c['seed']==711228 and c['steps']==1020 and c['batch']==8,'scope')
 orig=read(f['teacher']);need(sha('teacher')==c['full_report_sha'] and len(c['entries'])==len(actual)==len(orig['rows'])==16,'source full proof')
 by=collections.defaultdict(list)
 for x,y,g in zip(c['entries'],actual,orig['rows']):
  need(all(y[k]==v for k,v in x.items()) and y['actual_terminal'] is True and g['terminal'] and g['td_rows']==x['rows'] and g['labels_sha']==x['labels_sha'] and g['trace_sha']==x['trace_sha'],'replaced source label');by[x['mode']].append(x)
 geo=[H(json.dumps(x['map'],sort_keys=True,separators=(',',':')).encode()) for x in maps];need(geo==r['map_hashes'] and len(set(geo))==8 and set(geo).isdisjoint(c['train_map_hashes']),'not distinct heldout')
 fits={};seen=set();games=collections.defaultdict(collections.Counter);order_by={}
 for a in ('control','guide'):
  q=read(f[a+'_fit']);ordr=read(f[a+'_order']);rows=by[a];need(q['source']==s['source']==r['source'] and q['corpus_sha']==sha('corpus') and q['schema']==c['conditional_data_schema'] and q['source_tag']==c['conditional_source'] and q['full_resume'] is True and q['init_sha']==sha('initial')==ro['arms']['initial']['sha'] and q['candidate_sha']==sha(a)==ro['arms'][a]['sha'] and sha(a+'_order')==q['order_sha'] and len(q['steps'])==len(ordr)==1020 and q['before']['samples']==q['before']['swa_count']==0 and q['after']['samples']==8160 and q['after']['swa_count']==85,'not matched original optimizer')
  data=[]
  for i,x in enumerate(rows):
   p=f['teacher'].parent/f"full-{x['index']}-{x['seat']}-{a}"/'actual-search.npz';need(H(p.read_bytes())==x['labels_sha'],'foreign PVT rows');vv=numeric(p,'search_visits',(x['rows'],37),'<i4','i');data.append([any(v and is_fire(k) for k,v in enumerate(z)) for z in vv])
  covered=set();counter=collections.Counter();order_by[a]=[z[0] for z in ordr]
  for i,(z,st) in enumerate(zip(ordr,q['steps'])):
   j,ids=z;need(st['step']==i+1 and st['game']==j and st['rows']==ids and len(ids)==8 and all(0<=v<len(data[j]) for v in ids) and st['metrics']['samples']==(i+1)*8 and all(math.isfinite(st['metrics'][k]) for k in ('policy_loss_sum','value_loss_sum','td_loss_sum')),'miscounted update')
   covered.update((j,v) for v in ids);count=sum(data[j][v] for v in ids);need(count==st['fire_rows'],'not actual positive exposure');counter['fire']+=count
  need(len(covered)==q['unique_rows']==sum(len(z) for z in data) and counter['fire']==q['actual_fire_visit_samples'],'missing samples')
  d=q['blocks'][-1]['diag'];fits[a]=dict(actual_steps=1020,actual_samples=q['after']['samples'],unique_rows=len(covered),fire_presentations=counter['fire'],init=q['init_tensor_sha'],rank=d['rank'],actions=d['actions'],weight=q['candidate_sha'],post_lr=q['after']['lrs'])
 need(order_by['control']==order_by['guide'] and fits['control']['init']==fits['guide']['init'],'different seeds or game order')
 for a in ('initial','control','guide'):
  q=read(f[a+'_eval']);need(q['registration_sha']==sha('reg') and q['roster_sha']==sha('roster') and ev['arms'][a]['report_sha']==sha(a+'_eval') and q['model']['sha']==sha(a),'wrong evaluated weights')
  for g in q['facts']:
   i=g['index'];s0=g['seat'];key=(a,i,s0);need(key not in seen and i in range(8) and s0 in (0,1) and g['map']==geo[i] and g['game_seed']==maps[i]['seed'] and g['model_sha']==sha(a),'wrong heldout game');seen.add(key)
   p=f[a+'_eval'].parent;pref=f'{i}-{s0}';t=p/(pref+'-tape.json');u=p/(pref+'-funnel.json');need(H(t.read_bytes())==g['tape_sha'] and H(u.read_bytes())==g['funnel_sha'],'missing raw tape')
   tape=read(t);fu=read(u);need(len(tape)==len(fu)==(g['tick']+3)//4 and all(v['tick']==x[0]==4*k and bool(v['request'])==bool(x[1][s0].get('fire',False)) for k,(v,x) in enumerate(zip(fu,tape))),'truncated actual action')
   late=[v['tick'] for v in fu if v['decision_ms']>100];need(late==g['timeout_ticks'] and g['valid']==(not late) and abs(max(v['decision_ms'] for v in fu)-g['decision_ms']['max'])<1e-8 and all(math.isfinite(v['decision_ms']) and v['decision_ms']>=0 for v in fu),'bad local clock')
   ee=g['events'];own=[z for z in ee if z['owner']==s0];en=[z for z in ee if z['owner']!=s0];hits=sum(z['victim']!=s0 for z in own);selfhits=sum(z['victim']==s0 for z in own);other_self=sum(z['owner']==z['victim'] for z in en)
   need(sum(x['emitted'] for x in fu)==g['shots'] and hits==g['hits'] and selfhits==g['self_hits'] and other_self==g['enemy_self_hits'],'false hit counts')
   y=games[a];y['attempts']+=1;y['local_valid']+=g['valid'];y['wins']+=g['valid'] and g['score']==100;y['losses']+=g['valid'] and g['score']==0;y['pure_active_wins']+=g['valid'] and bool(g['active_clean_win']);y['enemy_self_only_wins']+=g['valid'] and g['score']==100 and hits==0 and other_self>0;y['shots']+=g['shots'];y['hits']+=hits;y['selfhits']+=selfhits;y['pre_windows']+=g['pre_damage_certified'];y['peak_ms']=max(y['peak_ms'],g['decision_ms']['max'])
 need(len(seen)==48 and all(v['attempts']==16 for v in games.values()),'incomplete panel')
 return dict(schema='katatank-r75-conditional-student-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(fit=fits,local_games={k:dict(v) for k,v in games.items()}),scope='Actual matched single-seat PVT source, original optimizer, raw student. All tests are separate responsive own geometries and measured local decision deadlines, not remote ABI proof or Baby.',may_promote=False,open=[dict(id='GUIDE_LABEL_DEGENERACY_AND_ORIGINAL_WARMUP',diagnosis='The two new local student wins arise from enemy self-hit only; the student fired nothing, creates no early window, and retains single-action diagnostic ordering. The guided source has no multi-action support, and all 8160 learner presentations are inside KataGo original initial 250000-sample 1/20 learning-rate warmup.',acceptance='Use an original explicitly supported no-warmup control on identical true data and update budgets, measuring actual gradients, policy labels and same-scope new complete responsive games without changing the current default. Independently seek true multi-action search supports with weaker prior and matched visit budget. Require offensive local wins and later actual native Baby independent tests before promotion.')])
