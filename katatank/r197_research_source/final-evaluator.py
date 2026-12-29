"""R197 final fixed 24 local-only evaluation. No held map opened by fixture/freeze.
Execution requires exact external authorization after all actual children and source are frozen."""
import time
START=time.perf_counter_ns()
import pathlib,json,hashlib,math,os,sys,subprocess,tempfile,argparse,resource,io
import torch,numpy as np
from katatank.duel_r174_eval import profile,identity,atomic,native_sha,arena,load,compiler,Oracle,physics,pub,FIRE
from katatank.duel_r187_optin import PublicEntry
from katatank.duel_r133_course import Graph,geom
from katatank.native_arena import action
from katatank.checkpoint import load_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.nn_features import ACTIONS
from katatank.duel_r158_eval import known_roots,actor as reference_actor,response as reference_response
from katatank.duel_r138_avoidance import restored
P=pathlib.Path(__file__).resolve().parent;W=P.parent;SRC=W/'R187-native-eval-code'
COMMIT=W/'R197-final-holdout-control/public-commitment.json'
# Never open private map geometry in fixture/freeze.
COMMIT_SHA='85ad4291f926f2e365017a6ad8b8fd600a2cc6c7be551823275a2c3bd2bbfe73'
OLD_EQ='4b673528fbd79c172477dec11f0cdee65b36d22d33a8309757eb930794a78c45'
OLD_COMP='3fecdf5c87cba95c7b32fe56de5a234ee022f4d028a9d0df7ba3ae1e03bccff2'
P0_SHA='361c6cda54771e233cdcb86387347b5e7030ba5e24440d7429f2d90844968fee'
P0_FP='c212175219b3769b181ccf1b26562aaec9b3a4e496ea9c1b39451d74e8699ed9'
KEYS=[dict(index=i,seat=s,arm=a) for i in range(4) for s in (0,1) for a in ('P0','P1','P2')]
def need(ok,msg):
 if not ok:raise ValueError(msg)
def H(b):return hashlib.sha256(b).hexdigest()
def sha(p):return H(pathlib.Path(p).read_bytes())
def rd(p):return json.loads(pathlib.Path(p).read_bytes())
def cb(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def path_under(s):
 p=(W/s).resolve();need(p.is_relative_to(W),'outside workspace');return p
def verify_art(x):
 p=path_under(x['path']);need(sha(p)==x['sha'],'artifact digest');return p
def source():
 profile();need(sha(COMMIT)==COMMIT_SHA and sha(W/'r187-recover-audit/report.json')==OLD_EQ and sha(W/'r187-compose/summary.json')==OLD_COMP,'pinned public commitments and R187 equivalence')
 q=identity();need(q['commit']=='95299edb8d0084a12b8645c93620d947f2209efd' and not q['dirty'],'frozen public evaluator source')
 return dict(original=q,script_sha=sha(__file__),r187_independent_sha=OLD_EQ,r187_summary_sha=OLD_COMP,held_public_commitment_sha=COMMIT_SHA,entry_mode='both',source_file_sha={n:sha(SRC/'katatank'/n) for n in ('duel_r187_optin.py','duel_r187_finite_candidate.py','duel_r184_own_cert.py','r174_old_mask.py','r174_static.py','duel_r136_raw_rival.py','duel_forward_cert.py','duel_flight_oracle.py','duel_fire_funnel.py','checkpoint.py')})
def model_info(spec):
 p=verify_art(spec);t=load_checkpoint(p,expected_file_sha256=spec['sha'],expected_config='b2c16',expected_batch=8,expected_optimizer='SGD',expected_no_lr_warmup=False)
 raw=model_fingerprint(t.model);swa=model_fingerprint(t.swa_model.module);swa_container=model_fingerprint(t.swa_model);n=int(t.swa_model.n_averaged)
 m=(t.swa_model.module if n>0 else t.model).eval();fp=model_fingerprint(m)
 info=dict(path=spec['path'],sha=spec['sha'],raw=raw,swa_module=swa,swa_container=swa_container,swa_n=n,producer_kind='swa' if n>0 else 'raw',producer_fp=fp,samples=t.state['global_step_samples'],optimizer=optimizer_digest(t.optimizer.state_dict()))
 return m,info
def lineage(spec):
 # Supplied only after both real training generations, verified external receipts.
 # Does not open or derive any new held geometry.
 need(set(spec)=={'P0','P1','P2'} and spec['P0']['checkpoint']['sha']==P0_SHA,'fixed three actual arms')
 ret={};prev=None
 for j,k in enumerate(('P0','P1','P2')):
  src=spec[k];m,info=model_info(src['checkpoint'])
  if j==0:
   need(set(src)=={'checkpoint'} and info['producer_fp']==P0_FP and info['swa_n']==0 and info['samples']==48,'actual P0 raw')
  else:
   need(set(src)=={'checkpoint','learner_report','generation_manifest','independent_review','training_admission'},'complete actual lineage receipts')
   report=rd(verify_art(src['learner_report']));manifest=rd(verify_art(src['generation_manifest']));review=rd(verify_art(src['independent_review']));admission=rd(verify_art(src['training_admission']))
   need(report['parent_sha']==prev['sha'] and report['candidate_sha']==info['sha'] and report['next_producer_fp']==info['producer_fp'] and report['status']=='RESEARCH_CHECKPOINT_NOT_STRENGTH_ACCEPTED','actual child report')
   need(report['before']['raw']==prev['raw'] and report['before']['swa_module']==prev['swa_module'] and report['before']['optimizer']==prev['optimizer'] and report['before']['samples']==prev['samples'],'continuous parent')
   need(report['after']['raw']==info['raw'] and report['after']['swa_module']==info['swa_module'] and report['after']['swa']==info['swa_container'] and report['after']['swa_n']==info['swa_n'] and report['after']['optimizer']==info['optimizer'] and report['after']['samples']==info['samples'] and info['samples']>prev['samples'],'actual child trained+reloaded')
   need(manifest['generation']==j-1 and len(manifest['games'])==12 and manifest['producer_checkpoint_sha']==prev['sha'] and manifest['producer_fp']==prev['producer_fp'],'actual generation on preceding producer')
   need(admission['approved'] is True and admission['generation']==j-1 and admission['scope']=='R197-natural-pvt-writer-v1' and admission['parent_sha']==prev['sha'] and len(admission['generations'])==j and admission['generations'][-1]['independent_pass'] is True and admission['generations'][-1]['manifest_sha']==src['generation_manifest']['sha'] and admission['generations'][-1]['review_sha']==src['independent_review']['sha'],'external review binding')
   need(report['binding']['authorization_sha']==src['training_admission']['sha'] and report['binding']['generation']==j-1,'child linked admitted corpus')
   # Require every generation game geometry to exclude held public digests.
   held=set(rd(COMMIT)['geometry_digests'])
   need(all(x['map_sha'] not in held for x in manifest['games']),'no held training map')
   need(isinstance(review,dict) and bool(review),'review artifact present')
  ret[k]=dict(**info,artifacts=src);prev=info
 return ret
def freeze(specpath,fixtures,out):
 need(sha(fixtures)==rd(fixtures.with_suffix('.sha.json'))['sha'],'fixture digest')
 fx=rd(fixtures);need(fx['source']==source() and fx['pass'] is True,'exact benign fixture')
 spec=rd(specpath);models=lineage(spec)
 q=dict(scope='R197-fixed24-own-raw-local-development-v1',source=source(),keys=KEYS,models=models,lineage_manifest_sha=sha(specpath),fixture_sha=sha(fixtures),public_commitment=rd(COMMIT),decision_timeout_ms=100,startup_timeout_ms=20000,core=5,serial=True,opponent='R187 mode=both exact optimized own old37 raw R136; no Baby; no website',deployment_scope='Host single core, no server resource parity or single-file verification')
 atomic(out,q);return q
def authorize(frpath,authpath,expected):
 # No geometry read until every external exact approval and all identity checks pass.
 need(sha(authpath)==expected,'explicit exact auth digest');fr=rd(frpath);a=rd(authpath)
 need(a.get('approved_to_run') is True and a.get('independent_evaluator_pass') is True and a.get('freeze_sha')==sha(frpath) and a.get('scope')==fr.get('scope')=='R197-fixed24-own-raw-local-development-v1','explicit exact authorization')
 need(fr['source']==source() and fr['keys']==KEYS and fr['decision_timeout_ms']==100 and fr['startup_timeout_ms']==20000 and fr['core']==5 and fr['serial'] is True and fr['public_commitment']==rd(COMMIT),'stable evaluator contract')
 need(set(fr['models'])=={'P0','P1','P2'},'frozen actual lineage')
 # Freeze already loaded and verified every real checkpoint; at run only re-hash
 # the authorized bytes before opening revealed maps. No hidden forward warmup
 # or loading two unrelated models into this key’s startup.
 for info in fr['models'].values():
  for spec in info['artifacts'].values():verify_art(spec)
 # Authority path is supplied at execution, never inferred from sealed folder.
 need(a['maps_sha']==fr['public_commitment']['maps_file_commitment'],'revealed map commitment')
 p=path_under(a['maps_path']);need(sha(p)==a['maps_sha'],'authorized map bytes')
 rows=rd(p);need(len(rows)==4 and [q['index'] for q in rows]==list(range(4)) and sorted(geom(q['map']) for q in rows)==sorted(fr['public_commitment']['geometry_digests']),'exact 4-map geometry roster')
 for q in rows:
  m=q['map'];need(m['cols']==18 and m['rows']==12 and m['width']==1728 and m['height']==1152 and m['shape']=='rectangle' and q['types']==['scout','scout'] and len(q['spawns'])==2 and q['map_sha']==geom(m),'ordinary two scout start')
 return fr,a,rows
def injured(t,s,hb,ha,ev,sb,sa):return bool(t>=60 and (ha[s]<hb[s] or sa[s]>sb[s] or any(x['victim']==s for x in ev)))
def timed_call(fn,deadline=100):
 begin=time.perf_counter_ns();cpu=time.thread_time_ns();res=None;err=None
 try:res=fn()
 except Exception as e:err=type(e).__name__
 ms=(time.perf_counter_ns()-begin)/1e6;cpu_ms=(time.thread_time_ns()-cpu)/1e6
 return res,ms,cpu_ms,err or ('deadline' if ms>deadline else None)
def run(frpath,authpath,expected,key,out):
 need(os.sched_getaffinity(0)=={5},'single core5 serial allocation');need(key in KEYS,'registered fixed key')
 fr,a,maps=authorize(frpath,authpath,expected);i,s,k=key['index'],key['seat'],key['arm'];row=maps[i];dest=out/f'{i}-{s}-{k}';dest.mkdir(parents=True,exist_ok=False)
 trace=dest/'trace.jsonl';trace.touch(exist_ok=False);events=[];shots=[0,0];calls=[0,0];peaks=[0.,0.];invalid=None;game=None;first=None;win=pre=steps=0;startup={};model=None
 try:
  tt=time.perf_counter_ns();load();compiler();startup['referee_and_safety_ms']=(time.perf_counter_ns()-tt)/1e6
  tt=time.perf_counter_ns();model,mi=model_info(fr['models'][k]['artifacts']['checkpoint']);need(mi=={n:v for n,v in fr['models'][k].items() if n!='artifacts'},'selected producer exact');startup['selected_model_ms']=(time.perf_counter_ns()-tt)/1e6
  entry=PublicEntry(mode='both');game=arena(row)
  tt=time.perf_counter_ns();g=Graph(row['map']);startup['own_raw_graph_ms']=(time.perf_counter_ns()-tt)/1e6
  with tempfile.TemporaryDirectory() as tmp:
   oracle=Oracle(tmp);startup['cold_process_to_game_ms']=(time.perf_counter_ns()-START)/1e6
   if startup['cold_process_to_game_ms']>20000:invalid=dict(seat=None,tick=0,reason='common_startup_deadline',ms=startup['cold_process_to_game_ms'])
   with trace.open('a') as f:
    while invalid is None and not game.terminal:
     tick=game.tick;before=native_sha(game);acts=[None,None];pubs=[None,None];ms=[None,None];cpus=[None,None];own=other=None;hb=[float(t.hp) for t in game.match.S.tanks[:2]];sb=list(game.match.S.stormHits[:2])
     def owncall():
      o,c=game.observation(s);pubs[s]=pub(o,c);ac,n,en,l,v=entry.actor(model,o,c);action(ac);return ac,dict(index=n,legal=en[2].tolist(),legal_fire=np.flatnonzero(en[2]&FIRE).tolist(),policy_logits=[float(x) if z else None for x,z in zip(l,en[2])],value_logits=v.tolist())
     def oppcall():
      o,c=game.observation(1-s);pubs[1-s]=pub(o,c);ac,pf,mask=entry.response(o,c,g);action(ac);return ac,dict(legacy_mask=mask,used_raw=bool(pf.get('used_raw',False)),reason=pf.get('reason'))
     for seat,fn in ((s,owncall),(1-s,oppcall)):
      val,ms[seat],cpus[seat],err=timed_call(fn);calls[seat]+=1;peaks[seat]=max(peaks[seat],ms[seat])
      if val is not None:acts[seat],detail=val;own=detail if seat==s else own;other=detail if seat!=s else other
      if err:invalid=dict(seat=seat,tick=tick,reason=err,ms=ms[seat]);break
     rec=dict(tick=tick,before_sha=before,public_sha=pubs,actions=acts,ms=ms,host_thread_ms=cpus,own=own,opponent=other,hp_before=hb,storm_before=sb,applied=False,invalid=invalid)
     if invalid is None:
      clones=[];em=[0,0]
      if tick>=60:
       for j in (0,1):
        b=game.clone();_,em[j]=physics(b,acts,j);clones.append(native_sha(b))
      ev=oracle.step(game,acts);need(all(x==native_sha(game) for x in clones),'original C emission/event replay');events.extend(ev);shots=[x+y for x,y in zip(shots,em)];steps+=1
      ha=[float(t.hp) for t in game.match.S.tanks[:2]];sa=list(game.match.S.stormHits[:2]);hurt=injured(tick,s,hb,ha,ev,sb,sa)
      if tick>=60 and own['legal_fire']:win+=1;pre+=first is None and not hurt
      if first is None and hurt:first=tick
      rec.update(applied=True,after_sha=native_sha(game),events=ev,emitted=em,hp_after=ha,storm=sa,own_battle_injury=hurt)
     f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n');f.flush()
     if steps%32==0 or invalid is not None:atomic(dest/'progress.json',dict(steps=steps,tick=game.tick,state_sha=native_sha(game),invalid=invalid))
 except Exception as e:
  if invalid is None:invalid=dict(seat=None,tick=game.tick if game is not None else 0,reason='host:'+type(e).__name__)
  (dest/'host-error.txt').write_text(repr(e))
 terminal=bool(game is not None and game.terminal);valid=terminal and invalid is None and all(x<=100 for x in peaks);pts=[float(x) for x in game.scores()[0]] if terminal else None
 hp=[float(t.hp) for t in game.match.S.tanks[:2]] if game is not None else None;storm=list(game.match.S.stormHits[:2]) if game is not None else None
 hits=[sum(x['owner']==j and x['victim']!=j for x in events) for j in (0,1)];selfh=[sum(x['owner']==j and x['victim']==j for x in events) for j in (0,1)]
 active=bool(valid and pts[s]==100 and hp[s]>0 and hp[1-s]<=0 and hits[s]>0 and not any(selfh) and storm[1-s]==0 and any(x['owner']==s and x['victim']==1-s and x['tick']>=game.tick-4 for x in events))
 if model is not None:need(model_fingerprint(model)==fr['models'][k]['producer_fp'],'unchanged producer')
 result=dict(key=key,source=source(),freeze_sha=sha(frpath),authorization_sha=expected,model=fr['models'][k],map_sha=row['map_sha'],valid=valid,terminal=terminal,score=pts[s] if valid else None,points=pts if valid else None,invalid=invalid,tick=game.tick if game is not None else None,terminal_sha=native_sha(game) if game is not None else None,trace_sha=sha(trace),steps=steps,calls=calls,peaks_ms=peaks,startup=startup,shots=shots,hits=hits,self_hits=selfh,events=events,hp=hp,storm=storm,first_damage=first,own_fire_windows=win,own_preinjury_windows=pre,active_clean_win=active,resource_scope=fr['deployment_scope'],own_affinity=sorted(os.sched_getaffinity(0)),rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,official_server_parity=False)
 atomic(dest/'result.json',result);return result
def fixture(out):
 need(os.sched_getaffinity(0)=={0},'fixture core0');ss=source();load();compiler()
 m,mi=model_info(dict(path='r148-grid97/trained.ckpt',sha=P0_SHA));need(mi['producer_fp']==P0_FP and mi['swa_n']==0,'P0 actual raw producer')
 rt,row=known_roots()[0];a=restored(row,rt);before=native_sha(a);o,c=a.observation(0);g=Graph(o['map']);entry=PublicEntry(mode='both')
 x=reference_actor(m,o,c);y=entry.actor(m,o,c);need(x[:2]==y[:2] and all(np.array_equal(i,j) for i,j in zip(x[2],y[2])) and np.array_equal(x[3],y[3]) and np.array_equal(x[4],y[4]),'own full exact values')
 u=reference_response(o,c,g);v=entry.response(o,c,g);need(u==v,'own old37 response equality');need(native_sha(a)==before,'fixture no game step')
 negatives=[]
 try:lineage({'P0':{'checkpoint':{'path':'r148-grid97/trained.ckpt','sha':P0_SHA}}})
 except ValueError:negatives.append('missing_P1_P2')
 else:raise AssertionError('incomplete accepted')
 # Timing rejection is real wall clock, deliberately no match application.
 _,ms,cpu,err=timed_call(lambda:time.sleep(.12));need(err=='deadline' and ms>100,'actual slow negative')
 need(not injured(0,0,[5,3],[3,3],[],[0,0],[0,0]) and injured(60,0,[3,3],[2,3],[dict(victim=0)], [0,0],[0,0]),'battle injury vs prep')
 result=dict(source=ss,pass_=True,model=mi,root=dict(id=rt['id'],public_sha=pub(o,c),native_sha=before,action=y[0],index=y[1],legal=y[2][2].tolist(),policy_logits=[float(x) if z else None for x,z in zip(y[3],y[2][2])],value=y[4].tolist(),raw=v[0],proof=v[1],old37_mask=v[2]),negatives=negatives,actual_slow_ms=ms,actual_slow_thread_ms=cpu,slow_rejected=True,no_new_games=True,held_geometry_unopened=True)
 result['pass']=True;atomic(out,result);atomic(out.with_suffix('.sha.json'),dict(sha=sha(out)))
 return result
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('phase',choices=['fixture','freeze','run']);q.add_argument('--out',required=True,type=pathlib.Path);q.add_argument('--spec',type=pathlib.Path);q.add_argument('--fixture',type=pathlib.Path);q.add_argument('--freeze',type=pathlib.Path);q.add_argument('--auth',type=pathlib.Path);q.add_argument('--expected-auth-sha');q.add_argument('--index',type=int);q.add_argument('--seat',type=int);q.add_argument('--arm');a=q.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if a.phase=='fixture':print(json.dumps(fixture(a.out),indent=2))
 elif a.phase=='freeze':freeze(a.spec,a.fixture,a.out)
 else:run(a.freeze,a.auth,a.expected_auth_sha,dict(index=a.index,seat=a.seat,arm=a.arm),a.out)
