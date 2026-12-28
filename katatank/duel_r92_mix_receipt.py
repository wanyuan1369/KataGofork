"""Actual two-source 857-row registered fit and entirely new map outcomes."""
import collections,hashlib,json,math,re,struct,zipfile
from pathlib import Path
from katatank.duel_course_review import H,read,need,inside
from katatank.duel_r73_findings_receipt import verify_files
from katatank.duel_r84_row_receipt import payload
from katatank.course92_row_commitment import FIELDS,TD,ROW_DOMAIN,REGISTRY_SHA
from katatank.duel_bridge_receipt import is_fire
SCHEMA='katatank-r92-actual-two-source-b4-v1'
def run(root,manifest,parent):
 root=Path(root).resolve();mf=Path(manifest);m=read(mf);need(m['schema']==SCHEMA and m['id']=='R92TwoSourceFit' and m['parent_receipt_sha256']==parent,'basis');f=verify_files(root,m);h=lambda k:H(f[k].read_bytes())
 c=read(f['corpus']);s=read(f['summary']);q=read(f['fit']);reg=read(f['registry']);old=read(f['old_fit']);fs=read(f['first_six']);o=reg['schedule']
 need(h('registry')==q['registry_sha']==s['registry_sha']==fs['registered_registry']==c['registry_sha']==REGISTRY_SHA and h('fit')==s['fit_sha'] and h('first_six')==s['first_six_sha'] and h('new_weight')==s['candidate_sha']==q['candidate_sha'] and h('init')==q['initial_sha'] and h('corpus')==s['corpus_sha'],'source and weight')
 need(o==c['order'] and len(o)==len(q['steps'])==2040 and q['actual_samples']==q['after']['samples']==16320 and q['actual_fire_visit_samples']==3103 and q['unique_rows']==857 and q['full_resume'] and q['after']['swa_count']==170 and q['baby_role']==s['baby_role']==c['baby_role']=='not_present' and len(fs['negatives'])==26 and fs['exposures_verified']==16320 and fs['initial']==q['before'] and q['before']==old['before'],'actual registered optimizer')
 maps0=read(f['index79']);maps1=read(f['index90'])
 orig={a:{(x['map'],x['seat']):x for x in v['facts'] if x['mode']=='guide'} for a,v in [('r79-course',maps0),('r90-root-course',maps1)]};need(len(orig['r79-course'])==24 and len(orig['r90-root-course'])==16 and len(reg['games'])==len(c['entries'])==40,'all 40 complete trail sources')
 n=0;fire=[];seen=set();arcount=collections.Counter()
 for g,e in zip(reg['games'],c['entries']):
  ar=e['archive'];key=(e['map'],e['seat']);z=orig[ar][key];N=e['rows'];p=root/ar/f"full-{e['index']}-{e['seat']}-guide"/'actual-search.npz';label=H(p.read_bytes())
  need(ar in orig and (ar,key) not in seen and label==e['labels_sha']==g['label']==z['labels_sha'] and e['trace_sha']==z['trace_sha'] and e['receipt']==(h('index79') if ar=='r79-course' else h('index90')) and e['receipt']==g['receipt'] and e['baby_role']=='not_present' and len(g['rows'])==N==z['td_rows'],'real dual source complete row');seen.add((ar,key))
  if ar=='r90-root-course':need(e['root_sha']==g['root_sha']==z['root_sha'] and e['root_tick']==g['root_tick']==z['root_tick'],'original failed root identity')
  with zipfile.ZipFile(p) as pack:arr={k:payload(pack,k,N,dt,shape) for k,(dt,shape) in list(FIELDS.items())+[('td',TD)]}
  flags=[]
  for i in range(N):
   hh=hashlib.sha256(ROW_DOMAIN);hh.update(bytes.fromhex(label));hh.update(struct.pack('<I',i))
   for k,(dt,shape) in list(FIELDS.items())+[('td',TD)]:
    raw,w=arr[k];hh.update(k.encode()+b'\0'+dt.encode()+b'\0'+bytes([len(shape)])+b''.join(struct.pack('<I',t) for t in shape));hh.update(raw[i*w:(i+1)*w])
   need(hh.hexdigest()==g['rows'][i],'actual original source tensor')
   raw,w=arr['search_visits'];v=struct.unpack('<'+'i'*37,raw[i*w:(i+1)*w]);need(sum(v)==16,'real16');flags.append(any(is_fire(k) and n>0 for k,n in enumerate(v)));n+=1;arcount[ar]+=1
  fire.append(flags)
 need(n==857 and arcount=={'r79-course':580,'r90-root-course':277},'all rows')
 exposure=collections.Counter();pergame=collections.Counter();firecnt=collections.Counter()
 for i,(pair,x) in enumerate(zip(o,q['steps']),1):
  g,ids=pair;need([x['game'],x['rows']]==pair and x['step']==i and x['metrics']['samples']==8*i and len(ids)==8 and x['fire_visit_rows']==sum(fire[g][k] for k in ids) and all(math.isfinite(x['metrics'][k]) for k in ('loss_sum','policy_loss_sum','value_loss_sum','td_loss_sum')) and all(math.isfinite(k) for k in x['gradients'].values()),'actual registered optimizer step')
  exposure.update((g,k) for k in ids);pergame[g]+=1;firecnt[c['entries'][g]['archive']]+=x['fire_visit_rows']
 need(len(exposure)==857 and sum(exposure.values())==16320 and pergame=={i:51 for i in range(40)} and firecnt=={'r79-course':2347,'r90-root-course':756},'fixed full dose')
 dev=read(f['eval']);ro=read(f['roster']);er=read(f['eval_reg']);maps=read(f['maps']);need(h('eval')==s['evaluation_sha'] and h('roster')==dev['roster_sha'] and h('eval_reg')==ro['registration_sha']==dev['registration_sha']==s['eval_registration_sha'] and h('maps')==er['test_map_sha'] and h('runner')==s['eval_runner_sha'],'frozen new independent evaluator')
 gm=[H(json.dumps(z['map'],sort_keys=True,separators=(',',':')).encode()) for z in maps];need(len(gm)==len(set(gm))==8 and gm==er['map_hashes'] and len(set(er['train_map_hashes']))==20 and set(er['train_map_hashes'])==set(c['train_map_hashes']) and not set(gm)&set(c['train_map_hashes']),'geometry training leakage')
 tokens=set()
 for ref in er['excluded_metadata']:
  path=inside(root,ref['file']);need(path.name!='test-maps.json','do not open older raw heldout geometry');raw=path.read_bytes();need(H(raw)==ref['sha'],'frozen prior metadata SHA mismatch');tokens.update(re.findall('[0-9a-f]{64}',raw.decode(errors='ignore')))
 need(len(er['excluded_metadata'])==91 and len(tokens)==er['hash_tokens']==2776 and not set(gm)&tokens,'new maps overlap historical metadata')
 games={}
 for arm,weight in [('world','old_weight'),('mixed','new_weight')]:
  z=read(f[arm+'_result']);need(z['source']==q['source'] and z['model']==ro['arms'][arm] and z['model']['sha']==h(weight) and z['registration_sha']==h('eval_reg') and z['roster_sha']==h('roster'),'frozen eval')
  seen=set();cnt=collections.Counter();peak=0
  for x in z['facts']:
   i=x['index'];se=x['seat'];need((i,se) not in seen and i in range(8) and se in (0,1) and x['map']==gm[i] and x['game_seed']==maps[i]['seed'],'registered pair');seen.add((i,se));d=f[arm+'_result'].parent;t=d/f'{i}-{se}-tape.json';u=d/f'{i}-{se}-funnel.json';need(H(t.read_bytes())==x['tape_sha'] and H(u.read_bytes())==x['funnel_sha'],'complete trace')
   tape=read(t);fu=read(u);need(len(tape)==len(fu)==(x['tick']+3)//4 and all(p[0]==y['tick']==v*4 and bool(p[1][se].get('fire',False))==bool(y['request']) for v,(p,y) in enumerate(zip(tape,fu))),'tape coverage')
   late=[y['tick'] for y in fu if y['decision_ms']>100];ms=max(y['decision_ms'] for y in fu);need(late==x['timeout_ticks'] and x['valid']==(not late) and abs(ms-x['decision_ms']['max'])<1e-8,'timing')
   cnt['valid']+=x['valid'];cnt['invalid']+=not x['valid'];cnt['losses']+=x['valid'] and x['score']==0;cnt['wins']+=x['valid'] and x['score']==100;cnt['shots']+=sum(y['emitted'] for y in fu);cnt['hits']+=sum(y['owner']==se and y['victim']!=se and y['hp_before_damage']>0 for y in x['events']);cnt['self_hits']+=sum(y['owner']==y['victim']==se for y in x['events']);cnt['early_windows']+=x['pre_damage_certified'];peak=max(peak,ms)
   if x['valid'] and x['score']==100:need(arm=='mixed' and (i,se)==(6,1) and x['shots']==x['hits']==0 and sum(v['owner']==v['victim']==1-se for v in x['events'])==3,'not active improved win')
  need(len(seen)==16 and all(cnt[k]==dev['arms'][arm][k] for k in ('valid','losses','wins','shots','hits','self_hits')),'actual heldout outcome')
  games[arm]=dict(cnt,max_ms=peak)
 return dict(schema='katatank-r92-actual-mixed-course-review-v1',batch=m['id'],parent_receipt_sha256=parent,manifest_sha256=H(mf.read_bytes()),facts=dict(rows=857,rows_by_archive=dict(arcount),exposures=16320,fire_exposures=dict(firecnt),new_map_count=8,training_geometry_count=20,excluded_metadata_count=91,old_hash_tokens=2776,actual_first_six_negatives=fs['negatives'],heldout_games=games,origin=dict(baby_role='not_present',baby_action_labels=False,opponent='own responsive rival training and evaluation',parameter_origin='original KataGo B4 seed711228 default warmup and original referee, fixed 40 game equal 51-batch dose')),scope='True two-source original course PVT from all R79 and R90 guide rows. Real new independent own-rival maps, passive opponent self-damage only win, no new active strength or standard Baby claim.',may_promote=False,open=[dict(id='ORIGINAL_STUDENT_WINDOW_AND_ACTIVE_STRENGTH',diagnosis='More true pre-damage recovery data did not deliver active wins. New 8 geometry sixteen valid games 1 opponent self-damage-only victory, 15 losses, no shots or preinjury legal fire. Previous 15 valid losses and timeout. Need original physical legal window and motion cause, not another unsupported NN score claim.',acceptance='Use real standard Baby evaluation-only diagnosis and source-derived worst-case safety/motion evidence to identify legal active windows. Change only independently reviewed physically valid source and preserve registered real target provenance. Re-evaluate actual full independent active games, strict timeouts and real external Baby before promotion.')])
