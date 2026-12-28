"""Exact matched 580-row original V15 capacity experiment and full local results."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_bridge_receipt import is_fire
from katatank.duel_r79_course_receipt import exact_keys,key
SCHEMA='katatank-r80-matched-course16-capacity-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R80MatchedCapacity' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 reg=read(f['source_reg']);src=read(f['source_index']);c=read(f['corpus']);order=read(f['order']);summ=read(f['summary']);g={key(x):x for x in src['facts']}
 need(len(g)==48 and h('source_index')==c['index_sha']==summ['source_index_sha'] and h('source_reg')==c['registration_sha'] and h('corpus')==summ['corpus_sha'] and h('order')==c['order_sha']==summ['sample_order_sha'] and c['seed']==711228 and c['steps']==len(order)==2040 and c['batch']==8 and c['training_only'] and c['complete_corpus'],'registered source')
 for x,y in zip(src['batches'],c['batches']):need(x==y or x['sha']==y.get('sha',y),'source batch identity')
 exact_keys(c['all48_entries'],set(g));train=[x for x in c['guide_entries']];exact_keys(train,{k for k in g if k[2]=='guide'})
 fire=[];total_rows=0;slots=[]
 for e in train:
  index=e['index'];s=e['seat'];a=e['mode'];k=key(e);z=g[k];p=f['source_reg'].parent/f'full-{index}-{s}-{a}'/'actual-search.npz'
  need(e['labels_sha']==z['labels_sha']==H(p.read_bytes()) and e['trace_sha']==z['trace_sha'] and e['rows']==z['td_rows'] and e['points']==z['points'] and reg['maps'][index]['map_sha']==e['map'],'exact natural record')
  n=e['rows'];total_rows+=n;slots.append(n);v=numeric(p,'search_visits',(n,37),'<i4','i');need(all(sum(q)==16 for q in v),'wrong root visit count');fire.append([any(is_fire(j) and v for j,v in enumerate(q)) for q in v])
 need(total_rows==580,'missing sample rows');counts=collections.Counter();game_count=collections.Counter();fire_steps=[]
 for j,ids in order:
  need(0<=j<len(slots) and len(ids)==8 and all(0<=k<slots[j] for k in ids),'foreign batch rows')
  counts.update((j,k) for k in ids);game_count[j]+=1;fire_steps.append(sum(fire[j][k] for k in ids))
 need(len(counts)==580 and list(game_count.values())==[85]*24 and sum(fire_steps)==3907,'incomplete/different sampling')
 fits={}
 for a in ('b2c16','b4c32'):
  q=read(f[a+'_fit']);pr=read(f[a+'_proof']);ns=read(f[a+'_negative']);z=summ['train'][a]
  need(q['source']==summ['source'] and q['source']['dirty'] is False and q['config']==a and q['corpus_sha']==h('corpus') and q['order_sha']==h('order') and q['proof_sha']==h(a+'_proof')==summ['verified_rows_sha'] and q['initial_sha']==h(a+'_initial')==z['initial_sha'] and q['candidate_sha']==h(a+'_trained')==z['candidate_sha'] and h(a+'_fit')==z['fit_sha'] and q['full_resume'] and q['actual_samples']==q['after']['samples']==16320 and q['before']['samples']==0 and q['after']['swa_count']==170 and q['actual_fire_visit_samples']==sum(fire_steps),'wrong optimizer identity or source')
  need(len(pr)==24 and all(x=={k:v for k,v in y.items() if k in x} for x,y in zip(train,pr)),'verify entries')
  need(set(ns)=={'fake-index','fake-label','wrong-batch','wrong-source','old8-visits','mixed-seat'} and all('course16 exact' in x for x in ns.values()),'source negative controls')
  need(q['before']['lrs']==q['after']['lrs']==[3e-6]*4+[1.5e-6]*2 and all(q['before'][k]!=q['after'][k] for k in ('raw','swa','optimizer')),'real original warmup')
  need(q['sample_count_receipt']=={f'{j}:{k}':v for (j,k),v in counts.items()} and len(q['steps'])==len(order),'actual batch accounting')
  for i,(o,r) in enumerate(zip(order,q['steps']),1):
   need(r['step']==i and [r['game'],r['rows']]==o and r['metrics']['samples']==i*8 and r['fire_visit_rows']==fire_steps[i-1] and all(math.isfinite(v) and v>=0 for v in r['gradients'].values()) and any(v>0 for v in r['gradients'].values()) and all(math.isfinite(r['metrics'][k]) for k in ('loss_sum','policy_loss_sum','value_loss_sum','td_loss_sum')),'incorrect training step')
  x=q['blocks'][0];y=q['blocks'][-1];fits[a]=dict(initial=x['metrics'],trained=y['metrics'],initial_diag=x['diag'],trained_diag=y['diag'],parameters=q['params'],samples=q['actual_samples'],swa_count=q['after']['swa_count'],changed_parameter_tensors=z['actual_params_changed'])
 er=read(f['eval_reg']);ro=read(f['roster']);es=read(f['eval']);maps=read(f['maps']);need(h('eval')==summ['eval_summary_sha'] and h('roster')==summ['roster_sha']==es['roster_sha'] and h('eval_reg')==ro['registration_sha']==es['registration_sha'] and h('maps')==er['test_map_sha'] and h('corpus')==er['corpus_sha']==ro['corpus_sha'],'eval source identity')
 gm=[H(json.dumps(z['map'],sort_keys=True,separators=(',',':')).encode()) for z in maps];need(gm==er['map_hashes'] and len(set(gm))==8 and not set(gm)&set(c['train_map_hashes']),'not heldout maps');games={}
 for a in ('b2c16-initial','b2c16-trained','b4c32-initial','b4c32-trained'):
  q=read(f[a+'_result']);s0=es['arms'][a];s=collections.Counter();seen=set();peak=0
  need(q['model']==ro['arms'][a] and q['source']==summ['source'] and q['registration_sha']==h('eval_reg') and q['roster_sha']==h('roster') and q['model']['sha']==h(a.replace('-','_')) and h(a+'_result')==s0['report_sha'],'model binding')
  for z in q['facts']:
   i=z['index'];seat=z['seat'];k=(i,seat);need(k not in seen and i in range(8) and seat in (0,1) and z['map']==gm[i] and z['game_seed']==maps[i]['seed'] and z['model_sha']==q['model']['sha'],'foreign test record');seen.add(k);d=f[a+'_result'].parent;t=d/f'{i}-{seat}-tape.json';u=d/f'{i}-{seat}-funnel.json';need(H(t.read_bytes())==z['tape_sha'] and H(u.read_bytes())==z['funnel_sha'],'tape missing')
   tape=read(t);fu=read(u);need(len(tape)==len(fu)==(z['tick']+3)//4 and all(x[0]==y['tick']==i*4 and bool(x[1][seat].get('fire',False))==bool(y['request']) for i,(x,y) in enumerate(zip(tape,fu))),'invalid complete action tape')
   ms=max(v['decision_ms'] for v in fu);late=[v['tick'] for v in fu if v['decision_ms']>100];need(late==z['timeout_ticks'] and z['valid']==(not late) and abs(ms-z['decision_ms']['max'])<1e-8,'false clock')
   hits=[e for e in z['events'] if e['owner']==seat and e['victim']!=seat and e['hp_before_damage']>0];selfhit=[e for e in z['events'] if e['owner']==seat==e['victim']]
   need(len(hits)==z['hits'] and len(selfhit)==z['self_hits'] and sum(v['emitted'] for v in fu)==z['shots'],'event attribution')
   s['attempts']+=1;s['valid']+=z['valid'];s['wins']+=z['valid'] and z['score']==100;s['draws']+=z['valid'] and z['score']==50;s['losses']+=z['valid'] and z['score']==0;s['hits']+=len(hits);s['shots']+=z['shots'];s['self_hits']+=len(selfhit);s['precon']+=z['pre_damage_certified'];s['active_wins']+=z['valid'] and z['active_clean_win'];peak=max(peak,ms)
  need(len(seen)==16 and all(s[k]==s0[k] for k in ('valid','wins','draws','losses','shots','hits','self_hits')),'summary mismatch');games[a]=dict(s,max_ms=peak)
 return dict(schema='katatank-r80-capacity-experiment-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(rows=580,exposures_per_arm=16320,fire_visit_exposures=3907,fits=fits,local_games=games),scope='All complete R79 guide examples with true conditional marginal visits; equal complete-game sampling, original PVT and SGD/SWA, independent own map local-clock outcomes. No external Baby match nor deployment approval.',may_promote=False,open=[dict(id='ORIGINAL_WARMUP_DATA_DOSE',diagnosis='Both independently fresh original V15 capacities trained on all 580 actual new multi-action labels with 16,320 samples, but both pure students lost every 16 valid holdout game. B4 feature/action ranking diversified and training fire-top match increased to 10/66; no actual holdout shot. Both remain in original initial <250k sample 1/20 warmup band.',acceptance='Matched single-factor original no-lr-warmup switch, same B4 initialization, true corpus sample order, optimizer/loss and fixed dose. Preserve R80 warmup comparator and all invalid attempts; same previous heldout maps now development paired, independent new geometry only after genuine improvement. No selection of intermediate training epoch by test.')])
