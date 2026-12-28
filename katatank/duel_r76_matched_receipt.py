"""Matched original CLI warmup and alternative root prior, complete and censored separate."""
import collections,json,math
from pathlib import Path
from katatank.duel_course_review import H,inside,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_ray_receipt import numeric
from katatank.duel_fresh_search_receipt import dist,gzip_data
from katatank.duel_forked_training_receipt import totals
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r76-original-warmup-soft-prior-v1'
def soft(f):
 r=read(f['soft_reg']);q=read(f['soft_report']);audit=read(f['soft_audit']);d=read(f['soft_diag'])
 need(r['budget']==16 and r['depth']==2 and r['behavior_temp']==.15 and r['guide']['post_noise_mix']==dict(control=0.,soft20=.2,soft35=.35,hard75=.75) and q['advance_gate'] is False and not q['qualifiers'] and H(f['soft_reg'].read_bytes())==q['registration_sha'] and H(f['soft_report'].read_bytes())==audit['report_sha']==d['report_sha'],'unpaired or changed source gate')
 refs={(v['map'],v['seat'],v['mode']):v for v in audit['facts']};maps={x['map_sha']:x['index'] for x in r['maps']};need(len(maps)==4 and len(refs)==len(audit['facts'])==len(q['rows'])==32,'missing censored roots')
 out=collections.defaultdict(collections.Counter);seen=set()
 for j in q['rows']:
  key=j['map'],j['seat'],j['mode'];mp,s,a=key;i=maps[mp];need(key in refs and key not in seen and s in (0,1) and a in r['modes'],'duplicate/substitution');seen.add(key);ref=refs[key];p=f['soft_reg'].parent/f'contact-{i}-{s}-{a}';tr=p/'trace.json.gz';labels=p/'actual-search.npz';need(H(tr.read_bytes())==j['trace_sha']==ref['trace_sha'] and H(labels.read_bytes())==j['labels_sha']==ref['labels_sha'] and j['td_rows']==0 and j['terminal'] is False and ref['terminal'] is False,'censored must not be training')
  x=json.loads(gzip_data(tr));n=j['roots'];need(len(x['actual'])==len(x['search'])==n and n>0,'missing roots')
  votes=numeric(labels,'search_visits',(n,37),'<i4','i');norm=numeric(labels,'target_normalized',(n,37),'<f8','d');legal=numeric(labels,'legal',(n,37),'|b1','?');ch=numeric(labels,'chosen',(n,),'<i8','q');quant=numeric(labels,'target_int16',(n,37),'<i2','h')
  g=out[a];g['roots']+=1;g['strict_pre_hit']+=j['strict_preinjury_hit'];g['window_roots']+=bool(j['windows']);g['hit_events']+=len(j['hits']);g['selfhit_events']+=len(j['self_hits']);g['decisions']+=n;g['over100']+=j['over100']
  need(j['over100']==sum(e['total_ms']>100 for e in x['actual']),'wrong elapsed')
  for k,(e,t) in enumerate(zip(x['actual'],x['search'])):
   v=votes[k];p0=norm[k];mask=legal[k];need(e['tick']==60+k*4==t['tick'] and e['chosen']==t['chosen']==ch[k] and mask[ch[k]] and sum(v)==16,'real action/visits');dist(p0,mask);need(max(abs(x-y) for x,y in zip(p0,totals(quant[k])))<1e-12,'quantized math')
   hist=collections.Counter()
   for pair,ct in t['joint']:
    need(pair[1-s]==-1 and ct>0,'fictitious opposing label');hist[pair[s]]+=ct
   need(v==tuple(hist[l] for l in range(37)),'invalid own marginal')
   g['multi_visited']+=sum(x>0 for x in v)>1;g['multi_processed']+=sum(x>0 for x in p0)>1;g['processed_diff_raw']+=max(abs(x-y) for x,y in zip(p0,totals(v)))>1e-8
   if a!='control':
    h=e['hint'];b=t['behavior_prob'];dist(b,mask);need(mask[h] and t['prior']['guide']['mix']==r['guide']['post_noise_mix'][a],'prior not fixed')
    g['offhint_raw_mass']+=1-v[h]/16;g['offhint_target_mass']+=1-p0[h];g['offhint_behavior_mass']+=1-b[h];g['alternative_chosen']+=ch[k]!=h;g['hint_chosen']+=ch[k]==h
  need(j['over100']==n,'timed scope mismatch')
 need(sum(z['decisions'] for z in out.values())==audit['counts']['rows']==286 and all(z['roots']==8 for z in out.values()) and all(out[a]['alternative_chosen']<4 for a in ('soft20','soft35')),'gate not failed')
 for a in ('soft20','soft35','hard75'):
  z=out[a];w=d['aggregate'][a];need(z['hint_chosen']==w['hint_selected'] and abs(z['offhint_behavior_mass']-w['offhint_behavior_mass_sum'])<1e-8 and abs(z['offhint_target_mass']-w['offhint_processed_mass_sum'])<1e-8,'misreported probabilities')
 return {k:dict(v) for k,v in out.items()}
def warmup(f):
 r=read(f['warm_reg']);s=read(f['warm_summary']);old=read(f['old_fit']);order=read(f['warm_order']);maps=read(f['warm_maps']);roster=read(f['warm_roster']);ev=read(f['warm_eval']);rr=read(f['warm_eval_reg'])
 Hf=lambda k:H(f[k].read_bytes());need(Hf('warm_reg')==s['fit_registration_sha'] and Hf('old_fit')==r['old_fit_sha'] and Hf('warm_order')==r['exact_order_sha']==s['exact_sample_order_sha']==Hf('old_order') and r['steps']==len(order)==1020 and r['batch']==8 and r['seed']==711228 and Hf('soft_reg')==r['sibling_registration_sha'] and Hf('warm_roster')==s['roster_sha']==ev['roster_sha'] and Hf('warm_eval')==s['eval_summary_sha'] and Hf('warm_eval_reg')==r['eval_registration_sha']==ev['registration_sha'],'not actual matched original study')
 geo=[H(json.dumps(m['map'],sort_keys=True,separators=(',',':')).encode()) for m in maps];need(geo==rr['map_hashes'] and len(set(geo))==8 and set(geo).isdisjoint(r['excluded_sibling_maps']),'new maps overlap')
 fits={};out={}
 for a in ('warmup','no-warmup'):
  q=read(f[a+'_fit']);flag=a=='no-warmup';need(q['source']==s['source']==r['source'] and q['candidate_sha']==Hf(a)==s['training'][a]['candidate_sha'] and q['flag_no_lr_warmup']==flag and q['full_resume'] is True and q['original_order_sha']==Hf('warm_order') and q['before']['samples']==q['before']['swa_count']==0 and q['after']['samples']==q['actual_samples']==8160 and q['after']['swa_count']==85 and q['fire_samples']==1610 and q['unique_rows']==158,'step/checkpoint mismatch')
  want=[v*(20 if flag else 1) for v in old['after']['lrs']];need(all(abs(x-y)<1e-15 for x,y in zip(want,q['after']['lrs'])) and len(q['steps'])==1020,'unexpected LR')
  for i,(z,v) in enumerate(zip(order,q['steps'])):
   need(v['step']==i+1 and v['game']==z[0] and v['rows']==z[1] and v['group_lr']==q['after']['lrs'] and v['metrics']['samples']==(i+1)*8,'not identical updates')
  tr=q['blocks'][-1]['training_actual'];fits[a]=dict(init=q['init_tensor_sha'],lr=q['after']['lrs'],fire_exact=tr['fire_exact'],actual_samples=8160,fire_samples=1610,raw=q['after']['raw'],actions=q['blocks'][-1]['diag']['actions'])
  if not flag:need(q['after']==old['after'] and Hf(a)==Hf('old_weight') and Hf(a)==old['candidate_sha'],'warmup control not exact R75')
  else:need('mismatch' in q['wrong_mode_rejected'] and 'mismatch' in q['default_omission_rejected'],'resume flag mismatch not rejected')
 need(fits['warmup']['init']==fits['no-warmup']['init'],'different initial tensors')
 for a in ('initial','warmup','no-warmup'):
  q=read(f[a+'_eval']);need(q['registration_sha']==Hf('warm_eval_reg') and q['roster_sha']==Hf('warm_roster') and q['model']['sha']==Hf(a) and ev['arms'][a]['report_sha']==Hf(a+'_eval'),'unbound evaluation source')
  g=collections.Counter();seen=set()
  for z in q['facts']:
   i=z['index'];s0=z['seat'];need((i,s0) not in seen and i in range(8) and s0 in (0,1) and z['map']==geo[i] and z['model_sha']==Hf(a) and z['game_seed']==maps[i]['seed'],'foreign game');seen.add((i,s0))
   p=f[a+'_eval'].parent;t=p/f'{i}-{s0}-tape.json';u=p/f'{i}-{s0}-funnel.json';need(H(t.read_bytes())==z['tape_sha'] and H(u.read_bytes())==z['funnel_sha'],'missing tapes');fu=read(u);tp=read(t);need(len(tp)==len(fu)==(z['tick']+3)//4 and all(x[0]==y['tick']==4*k and bool(x[1][s0].get('fire',False))==bool(y['request']) for k,(x,y) in enumerate(zip(tp,fu))),'wrong trajectory')
   late=[v['tick'] for v in fu if v['decision_ms']>100];need(z['timeout_ticks']==late and z['valid']==(not late) and abs(max(v['decision_ms'] for v in fu)-z['decision_ms']['max'])<1e-8,'local invalid')
   hits=sum(x['owner']==s0 and x['victim']!=s0 for x in z['events']);selfhit=sum(x['owner']==x['victim']==s0 for x in z['events']);need(sum(v['emitted'] for v in fu)==z['shots'] and hits==z['hits'] and selfhit==z['self_hits'],'event mismatch')
   g['local_valid']+=z['valid'];g['wins']+=z['valid'] and z['score']==100;g['losses']+=z['valid'] and z['score']==0;g['shots']+=z['shots'];g['hits']+=hits;g['selfhits']+=selfhit;g['pre_damage_windows']+=z['pre_damage_certified'];g['peak_ms']=max(g['peak_ms'],z['decision_ms']['max'])
  need(len(seen)==16,'incomplete arm');out[a]=dict(g)
 return dict(fits=fits,local_games=out)
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R76WarmupAndSoftPrior' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m)
 return dict(schema='katatank-r76-warmup-soft-probe-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(soft=soft(f),warmup=warmup(f)),scope='Matched original option for own fast student; separate actual censored prior exploration, no full terminal TD. Local evaluation only, no external Baby success or deployment.',may_promote=False,open=[dict(id='ORIGINAL_AUGMENTATION_AND_BEHAVIOR_TEMPERATURE',diagnosis='Original no-warmup improved a fire-label subset but not actual offense. Weak prior restored alternative visits and policy mass, but fixed behavior temperature suppresses sampled alternatives, and the predeclared full-course gate failed.',acceptance='Evaluate original behavior temperature schedule as an explicitly mapped original formula and independently verify full original-C geometric symmetries before applying original symmetry augmentation. Preserve actual controls and failures; do not retrospectively accept censored roots as terminal PVT or conflate alternative mass with real successful control.')])
