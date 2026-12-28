"""Review fully registered new ego rows and actual failed R87 matched fit."""
import hashlib,json,struct,zipfile,math,collections
from pathlib import Path
from katatank.duel_course_review import H,read,need
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r84_row_receipt import payload
from katatank.course87_row_commitment import FIELDS,TD,ROW_DOMAIN,REGISTRY_SHA
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r87-actual-egocentric-b4-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R87EgocentricFit' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 a=read(f['admission']);s=read(f['summary']);q=read(f['fit']);reg=read(f['registry']);old=read(f['old_fit']);o=read(f['order']);fs=read(f['first_six'])
 need(h('admission')==s['data_admission_sha'] and h('registry')==q['registry_sha']==s['registry_sha']==REGISTRY_SHA==fs['registered_registry'] and h('fit')==s['fit_sha'] and h('first_six')==s['first_six_sha'] and h('new_weight')==s['candidate_sha']==q['candidate_sha'] and h('init')==q['initial_sha'],'source and weight')
 need(reg['schedule']==o and len(o)==len(q['steps'])==len(old['steps'])==2040 and a['registered_dose']['steps']==2040 and q['actual_samples']==q['after']['samples']==16320 and q['actual_fire_visit_samples']==3907 and q['unique_rows']==580 and q['full_resume'] and q['after']['swa_count']==170 and q['baby_role']==s['baby_role']=='not_present' and len(fs['negatives'])==18 and fs['exposures_verified']==16320 and fs['initial']==q['before'],'registered optimizer')
 orig=read(f['source_index']);expected={(v['map'],v['seat']):v for v in orig['facts'] if v['mode']=='guide'};need(len(reg['games'])==len(a['entries'])==len(expected)==24,'all guide games')
 n=0;fire=[]
 for g,e in zip(reg['games'],a['entries']):
  src=f['source_index'].parent/f"full-{e['index']}-{e['seat']}-guide"/'actual-search.npz';dst=f['conversion_reg'].parent/e['file'];N=e['rows'];z=expected[(e['map'],e['seat'])]
  need(H(src.read_bytes())==e['labels_sha']==g['label']==z['labels_sha'] and H(dst.read_bytes())==e['converted_sha']==g['converted'] and len(g['rows'])==N and z['td_rows']==N,'double actual source')
  with zipfile.ZipFile(src) as x,zipfile.ZipFile(dst) as y:
   fields={**FIELDS,'td':TD};arr={}
   for k,(dt,shape) in fields.items():
    aa,w=payload(x,k,N,dt,shape);bb,_=payload(y,k,N,dt,shape)
    if k not in ('spatial','cell'):need(aa==bb,'original target payload changed')
    arr[k]=(bb,w)
  flag=[]
  for i in range(N):
   h2=hashlib.sha256(ROW_DOMAIN);h2.update(bytes.fromhex(g['label']));h2.update(struct.pack('<I',i))
   for k,(dt,shape) in fields.items():
    b,w=arr[k];h2.update(k.encode()+b'\0'+dt.encode()+b'\0'+bytes([len(shape)])+b''.join(struct.pack('<I',t) for t in shape));h2.update(b[i*w:(i+1)*w])
   need(h2.hexdigest()==g['rows'][i],'row commitment')
   b,w=arr['search_visits'];v=struct.unpack('<'+'i'*37,b[i*w:(i+1)*w]);need(sum(v)==16,'wrong visits');flag.append(any(is_fire(k) and n>0 for k,n in enumerate(v)));n+=1
  fire.append(flag)
 need(n==580,'all row proof');counts=collections.Counter()
 for i,(pair,x,y) in enumerate(zip(o,q['steps'],old['steps']),1):
  g,ids=pair;need([x['game'],x['rows']]==[y['game'],y['rows']]==pair and x['step']==y['step']==i and x['metrics']['samples']==8*i and x['fire_visit_rows']==y['fire_visit_rows']==sum(fire[g][k] for k in ids) and math.isfinite(x['metrics']['loss_sum']) and all(math.isfinite(k) for k in x['gradients'].values()),'actual fit step');counts.update((g,k) for k in ids)
 need(len(counts)==580 and sum(counts.values())==16320,'whole exposure')
 dev=read(f['eval']);ro=read(f['roster']);er=read(f['eval_reg']);maps=read(f['maps']);need(h('eval')==s['evaluation_sha'] and h('roster')==dev['roster_sha'] and h('eval_reg')==ro['registration_sha']==dev['registration_sha'] and h('maps')==h('old_maps') and s['holdout_gate'] is False and s['holdout_games']==0,'reused development, unopened new holdout')
 gm=[H(json.dumps(z['map'],sort_keys=True,separators=(',',':')).encode()) for z in maps];need(len(gm)==len(set(gm))==8,'map keys')
 games={}
 for arm,weight in [('world','old_weight'),('ego','new_weight')]:
  z=read(f[arm+'_result']);need(z['source']==s['eval_source'] and z['model']==ro['arms'][arm] and z['model']['sha']==h(weight) and z['registration_sha']==h('eval_reg') and z['roster_sha']==h('roster'),'frozen eval')
  seen=set();cnt=collections.Counter();peak=0
  for x in z['facts']:
   i=x['index'];se=x['seat'];need((i,se) not in seen and i in range(8) and se in (0,1) and x['map']==gm[i] and x['game_seed']==maps[i]['seed'],'registered pair');seen.add((i,se));d=f[arm+'_result'].parent;t=d/f'{i}-{se}-tape.json';u=d/f'{i}-{se}-funnel.json';need(H(t.read_bytes())==x['tape_sha'] and H(u.read_bytes())==x['funnel_sha'],'complete trace')
   tape=read(t);fu=read(u);need(len(tape)==len(fu)==(x['tick']+3)//4 and all(p[0]==q['tick']==v*4 and bool(p[1][se].get('fire',False))==bool(q['request']) for v,(p,q) in enumerate(zip(tape,fu))),'tape coverage')
   late=[a['tick'] for a in fu if a['decision_ms']>100];ms=max(a['decision_ms'] for a in fu);need(late==x['timeout_ticks'] and x['valid']==(not late) and abs(ms-x['decision_ms']['max'])<1e-8,'timing')
   cnt['valid']+=x['valid'];cnt['invalid']+=not x['valid'];cnt['losses']+=x['valid'] and x['score']==0;cnt['wins']+=x['valid'] and x['score']==100;cnt['shots']+=sum(a['emitted'] for a in fu);cnt['hits']+=sum(a['owner']==se and a['victim']!=se and a['hp_before_damage']>0 for a in x['events']);cnt['self_hits']+=sum(a['owner']==a['victim']==se for a in x['events']);cnt['early_windows']+=x['pre_damage_certified'];peak=max(peak,ms)
  need(len(seen)==16 and all(cnt[k]==dev['arms'][arm][k] for k in ('valid','losses','wins','shots','hits','self_hits')),'actual dev outcome')
  games[arm]=dict(cnt,max_ms=peak)
 return dict(schema='katatank-r87-new-ego-actual-training-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(rows=580,exposures=16320,fire_exposures=3907,original_components_per_step_logged=all('policy_loss_sum' in x['metrics'] for x in q['steps']),new_input_registry=REGISTRY_SHA,first_six_negatives=fs['negatives'],dev_games=games,holdout_games=0,origin=dict(baby_role='not_present',baby_action_labels=False,opponent='own responsive rival',parameters='original V15 B4 seed711228 exactly same init tensors, original warmup, original referee public coordinates')),scope='Distinct new registered egocentric source, complete real original-label rows and exact training dose. Same old R80 developer maps, no new holdout. Legacy step missing separate PVT telemetry noted; actual original loss and weights exist. No Baby or win promotion.',may_promote=False,open=[dict(id='FAILURE_STATE_ORIGINAL_COURSE_TRANSFER',diagnosis='Ego projection improved spatial direction readability but actual 2040 matched original B4 training failed to create new wins; 15 common strict old dev both lost, ego single late hit and one timeout. Changing representation alone has no robust strength result.',acceptance='Use real pre-damage states actually visited by failed student policies to generate new own original-search PVT natural terminal continuation data on predeclared all-loss paths. Prove full exact source/real legal root and own response, retain all failures, original target processing and independent new heldout strength gate.')])
