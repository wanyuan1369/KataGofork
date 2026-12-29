"""R200 retention fixed 48 local-only evaluation. No new map opened by fixture/freeze.
One postgame dictionary indexing fix, roster/lineage changes only; execution requires exact independent approval."""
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
KEYS=[dict(index=i,seat=s,arm=a) for i in range(8) for s in (0,1) for a in ('P1','P2','P2R')]
PRIOR_FREEZE=W/'r197-final-eval-prep/freeze.json'
PRIOR_FREEZE_SHA='f6fd20c84c05f8025f652562e2e3229045c49bbe20cd2588a3c0478dc3fa0b8a'
P1_AUDIT=W/'r197-g0-learner-independent-audit/report.json'
P2_AUDIT=W/'r197-g1-learner-independent-audit/report.json'
P1_AUDIT_SHA='16f60755a7e87b988e5375151b2006618965c5eb6fbd55be99b738ca19d8120f'
P2_AUDIT_SHA='7d005912e1ab1a13773638d9846e0fbef113148e0e183496b531838943a24617'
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
 need(sha(PRIOR_FREEZE)==PRIOR_FREEZE_SHA and sha(P1_AUDIT)==P1_AUDIT_SHA and sha(P2_AUDIT)==P2_AUDIT_SHA and sha(P/'original-frozen.py')=='aab33c2e0c2c3252d97c2f3d66589bb11a7ccfe768c1d86834e656e95139e70f','old evaluator and learner audit pins')
 return dict(original=q,script_sha=sha(__file__),old_evaluator_sha=sha(P/'original-frozen.py'),prior_eval_freeze_sha=PRIOR_FREEZE_SHA,prior_p1_audit_sha=P1_AUDIT_SHA,prior_p2_audit_sha=P2_AUDIT_SHA,r187_independent_sha=OLD_EQ,r187_summary_sha=OLD_COMP,prior_held_public_commitment_sha=COMMIT_SHA,entry_mode='both',source_file_sha={n:sha(SRC/'katatank'/n) for n in ('duel_r187_optin.py','duel_r187_finite_candidate.py','duel_r184_own_cert.py','r174_old_mask.py','r174_static.py','duel_r136_raw_rival.py','duel_forward_cert.py','duel_flight_oracle.py','duel_fire_funnel.py','checkpoint.py')})
def model_info(spec):
 p=verify_art(spec);t=load_checkpoint(p,expected_file_sha256=spec['sha'],expected_config='b2c16',expected_batch=8,expected_optimizer='SGD',expected_no_lr_warmup=False)
 raw=model_fingerprint(t.model);swa=model_fingerprint(t.swa_model.module);swa_container=model_fingerprint(t.swa_model);n=int(t.swa_model.n_averaged)
 m=(t.swa_model.module if n>0 else t.model).eval();fp=model_fingerprint(m)
 info=dict(path=spec['path'],sha=spec['sha'],raw=raw,swa_module=swa,swa_container=swa_container,swa_n=n,producer_kind='swa' if n>0 else 'raw',producer_fp=fp,samples=t.state['global_step_samples'],optimizer=optimizer_digest(t.optimizer.state_dict()))
 return m,info
def public_roster(commitment,expected):
 p=pathlib.Path(commitment).resolve();need(p.is_relative_to(W) and sha(p)==expected,'independent digest-only public commitment')
 x=rd(p);need(x.get('count')==8 and x.get('registered_games')==48 and len(x.get('geometry_digests',[]))==8 and len(set(x['geometry_digests']))==8,'prospective 8x2x3')
 need(all(isinstance(h,str) and len(h)==64 for h in x['geometry_digests']) and isinstance(x.get('maps_file_commitment'),str) and len(x['maps_file_commitment'])==64,'digest-only')
 need(not any(k in x for k in ('maps','spawns','seeds','geometry','walls','nodes')),'no geometry in public commitment')
 prior=rd(PRIOR_FREEZE);need(not set(x['geometry_digests'])&set(prior['public_commitment']['geometry_digests']),'exclude prior revealed held geometry')
 return x
def lineage(spec):
 need(set(spec)=={'P1','P2','P2R'},'exact three arms')
 prior=rd(PRIOR_FREEZE);ret={}
 for k in ('P1','P2'):
  expected=prior['models'][k];need(spec[k]==expected['artifacts'],'actual existing frozen producer')
  _,info=model_info(spec[k]['checkpoint']);need(info=={n:v for n,v in expected.items() if n!='artifacts'},'actual frozen producer reloaded')
  ret[k]=dict(**info,artifacts=spec[k])
 child=spec['P2R']
 need(set(child)=={'checkpoint','learner_report','independent_review','training_admission','external_binding'},'complete actual retention lineage')
 _,info=model_info(child['checkpoint']);report=rd(verify_art(child['learner_report']));review=rd(verify_art(child['independent_review']));ad=rd(verify_art(child['training_admission']));binding=rd(verify_art(child['external_binding']))
 # External exact independent reviewer provides a compact schema after actual
 # training; do not guess future report/optimizer receipt field names.
 need(binding.get('scope')=='R200-retention-P2R-actual-lineage-v1' and binding.get('approved') is True and binding.get('independent_pass') is True,'actual independent P2R binding')
 need(binding.get('candidate')==info and binding.get('learner_report_sha')==child['learner_report']['sha'] and binding.get('independent_review_sha')==child['independent_review']['sha'] and binding.get('training_admission_sha')==child['training_admission']['sha'],'exact candidate/report/independent/admission')
 need(binding.get('parent_arm')=='P1' and binding.get('parent_checkpoint_sha')==ret['P1']['sha'] and binding.get('parent_optimizer_digest')==ret['P1']['optimizer'] and binding.get('parent_swa_fingerprint')==ret['P1']['swa_container'] and info['samples']==ret['P1']['samples']+576,'actual dose-matched P1 continuation')
 need(binding.get('shuffle_seed')==197321 and binding.get('selected_exposures')==576 and binding.get('optimizer_steps')==72 and binding.get('written_copy_window')==2492 and binding.get('g0_manifest_sha')=='bb58eddcf289f85e7bca8d924d845888cdd4666e15c88b87f357dbbe8922c530' and binding.get('g1_manifest_sha')=='6a7ad9953da9fa6767c19faa619c2478560d2fc73310b9820315733b6d6fc916','fixed retention-only treatment and unchanged original data')
 need(bool(report) and bool(review) and bool(ad),'actual records present')
 ret['P2R']=dict(**info,artifacts=child)
 return ret
def freeze(specpath,fixtures,out,commitment,expected_commitment):
 need(sha(fixtures)==rd(fixtures.with_suffix('.sha.json'))['sha'],'fixture digest');fx=rd(fixtures);need(fx['source']==source() and fx['pass'] is True,'exact benign fixture')
 public=public_roster(commitment,expected_commitment);spec=rd(specpath);models=lineage(spec)
 q=dict(scope='R200-retention-fixed48-own-raw-local-development-v1',source=source(),keys=KEYS,models=models,lineage_manifest_sha=sha(specpath),fixture_sha=sha(fixtures),public_commitment=public,public_commitment_sha=expected_commitment,public_commitment_path=str(pathlib.Path(commitment).resolve().relative_to(W)),decision_timeout_ms=100,startup_timeout_ms=20000,core=5,serial=True,opponent='R187 mode=both exact optimized own old37 raw R136; no Baby; no website',deployment_scope='Host single core, no server resource parity or single-file verification')
 atomic(out,q);return q
def authorize(frpath,authpath,expected):
 need(sha(authpath)==expected,'explicit exact auth digest');fr=rd(frpath);a=rd(authpath)
 need(a.get('approved_to_run') is True and a.get('independent_evaluator_pass') is True and a.get('freeze_sha')==sha(frpath) and a.get('scope')==fr.get('scope')=='R200-retention-fixed48-own-raw-local-development-v1','explicit exact authorization')
 need(fr['source']==source() and fr['keys']==KEYS and fr['decision_timeout_ms']==100 and fr['startup_timeout_ms']==20000 and fr['core']==5 and fr['serial'] is True and fr['public_commitment']==public_roster(path_under(fr['public_commitment_path']),fr['public_commitment_sha']),'stable evaluator contract')
 need(set(fr['models'])=={'P1','P2','P2R'},'frozen actual lineage')
 for info in fr['models'].values():
  for spec in info['artifacts'].values():verify_art(spec)
 need(a['maps_sha']==fr['public_commitment']['maps_file_commitment'],'revealed map commitment')
 p=path_under(a['maps_path']);need(sha(p)==a['maps_sha'],'authorized map bytes')
 rows=rd(p);need(len(rows)==8 and [q['index'] for q in rows]==list(range(8)) and sorted(geom(q['map']) for q in rows)==sorted(fr['public_commitment']['geometry_digests']),'exact 8-map geometry roster')
 for q in rows:
  m=q['map'];need(m['cols']==18 and m['rows']==12 and m['width']==1728 and m['height']==1152 and m['shape']=='rectangle' and q['types']==['scout','scout'] and len(q['spawns'])==2 and q['map_sha']==geom(m),'ordinary two scout start')
 return fr,a,rows
def terminal_points(game):
 if not game.terminal:return None
 scores=game.scores()[0]
 need(isinstance(scores,dict) and set(scores)=={0,1},'original score seat keys')
 values=[float(scores[j]) for j in (0,1)]
 need(all(v in (0.,50.,100.) for v in values) and sum(values)==100.,'original 2p points')
 return values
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
 terminal=bool(game is not None and game.terminal);valid=terminal and invalid is None and all(x<=100 for x in peaks);pts=terminal_points(game) if terminal else None
 hp=[float(t.hp) for t in game.match.S.tanks[:2]] if game is not None else None;storm=list(game.match.S.stormHits[:2]) if game is not None else None
 hits=[sum(x['owner']==j and x['victim']!=j for x in events) for j in (0,1)];selfh=[sum(x['owner']==j and x['victim']==j for x in events) for j in (0,1)]
 active=bool(valid and pts[s]==100 and hp[s]>0 and hp[1-s]<=0 and hits[s]>0 and not any(selfh) and storm[1-s]==0 and any(x['owner']==s and x['victim']==1-s and x['tick']>=game.tick-4 for x in events))
 if model is not None:need(model_fingerprint(model)==fr['models'][k]['producer_fp'],'unchanged producer')
 result=dict(key=key,source=source(),freeze_sha=sha(frpath),authorization_sha=expected,model=fr['models'][k],map_sha=row['map_sha'],valid=valid,terminal=terminal,score=pts[s] if valid else None,points=pts if valid else None,invalid=invalid,tick=game.tick if game is not None else None,terminal_sha=native_sha(game) if game is not None else None,trace_sha=sha(trace),steps=steps,calls=calls,peaks_ms=peaks,startup=startup,shots=shots,hits=hits,self_hits=selfh,events=events,hp=hp,storm=storm,first_damage=first,own_fire_windows=win,own_preinjury_windows=pre,active_clean_win=active,resource_scope=fr['deployment_scope'],own_affinity=sorted(os.sched_getaffinity(0)),rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,official_server_parity=False)
 atomic(dest/'result.json',result);return result
def score_fixture():
 from katatank.native_arena import NativeArena
 pts=((0.,0.),(720.,0.),(720.,520.),(0.,520.))
 mp=dict(width=720.,height=520.,outline=[dict(x=x,y=y) for x,y in pts],walls=[dict(x1=x,y1=y,x2=u,y2=v,border=True) for (x,y),(u,v) in zip(pts,pts[1:]+pts[:1])],nodes=[])
 facts=[]
 # Actual original C one applied 4-frame physical transition per fixture.
 # Prepared synthetic battle state only, never an evaluation geometry/game.
 for hero in (0,1,None):
  a=NativeArena(mp,[dict(x=337.,y=260.,angle=0.),dict(x=383.,y=260.,angle=math.pi)],['scout','scout'],seed=187001)
  a.match.S.tick=60
  for j in (0,1):a.match.S.tanks[j].hp=1
  need(terminal_points(a) is None,'nonterminal has no score')
  ac=[dict(move=0,turn=0,fire=hero is None or j==hero) for j in (0,1)]
  a.advance(ac);need(a.terminal,'actual original C terminal')
  raw=a.scores()[0];got=terminal_points(a);expected=[50.,50.] if hero is None else [100. if j==hero else 0. for j in (0,1)]
  need(got==expected,'actual indexed C terminal')
  # Reverse insertion order without altering values: correction must be invariant.
  class ScoreOrder:
   terminal=True
   def scores(self):return dict(reversed(list(raw.items()))),None
  need(terminal_points(ScoreOrder())==got,'score dictionary insertion order independent')
  facts.append(dict(hero=hero,raw_dict_order=list(raw),actual_points=got,reversed_dict_points=terminal_points(ScoreOrder()),native_sha=native_sha(a),score_key_bug_old=[float(j) for j in raw]))
 # malformed result is rejected, never turns absent seat into zero or a win.
 class Wrong:
  terminal=True
  def scores(self):return {1:100.},None
 try:terminal_points(Wrong())
 except ValueError:pass
 else:raise AssertionError('missing original seat accepted')
 return facts
def fixture(out):
 need(os.sched_getaffinity(0)=={0},'fixture core0');ss=source();load();compiler()
 prior=rd(PRIOR_FREEZE)['models']['P1'];m,mi=model_info(prior['artifacts']['checkpoint']);need(mi=={n:v for n,v in prior.items() if n!='artifacts'},'actual P1 frozen producer')
 rt,row=known_roots()[0];a=restored(row,rt);before=native_sha(a);o,c=a.observation(0);g=Graph(o['map']);entry=PublicEntry(mode='both')
 x=reference_actor(m,o,c);y=entry.actor(m,o,c);need(x[:2]==y[:2] and all(np.array_equal(i,j) for i,j in zip(x[2],y[2])) and np.array_equal(x[3],y[3]) and np.array_equal(x[4],y[4]),'own full exact values')
 u=reference_response(o,c,g);v=entry.response(o,c,g);need(u==v,'own old37 response equality');need(native_sha(a)==before,'fixture no game step')
 negatives=[]
 try:lineage({'P1':prior['artifacts']})
 except ValueError:negatives.append('missing_P2_P2R')
 else:raise AssertionError('incomplete accepted')
 # Timing rejection is real wall clock, deliberately no match application.
 _,ms,cpu,err=timed_call(lambda:time.sleep(.12));need(err=='deadline' and ms>100,'actual slow negative')
 need(not injured(0,0,[5,3],[3,3],[],[0,0],[0,0]) and injured(60,0,[3,3],[2,3],[dict(victim=0)], [0,0],[0,0]),'battle injury vs prep')
 cases=score_fixture();result=dict(source=ss,pass_=True,score_fixtures=cases,model=mi,root=dict(id=rt['id'],public_sha=pub(o,c),native_sha=before,action=y[0],index=y[1],legal=y[2][2].tolist(),policy_logits=[float(x) if z else None for x,z in zip(y[3],y[2][2])],value=y[4].tolist(),raw=v[0],proof=v[1],old37_mask=v[2]),negatives=negatives,actual_slow_ms=ms,actual_slow_thread_ms=cpu,slow_rejected=True,no_new_games=True,held_geometry_unopened=True)
 result['pass']=True;atomic(out,result);atomic(out.with_suffix('.sha.json'),dict(sha=sha(out)))
 return result
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('phase',choices=['fixture','freeze','run']);q.add_argument('--out',required=True,type=pathlib.Path);q.add_argument('--spec',type=pathlib.Path);q.add_argument('--fixture',type=pathlib.Path);q.add_argument('--freeze',type=pathlib.Path);q.add_argument('--auth',type=pathlib.Path);q.add_argument('--expected-auth-sha');q.add_argument('--commitment',type=pathlib.Path);q.add_argument('--expected-commitment-sha');q.add_argument('--index',type=int);q.add_argument('--seat',type=int);q.add_argument('--arm');a=q.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
 if a.phase=='fixture':print(json.dumps(fixture(a.out),indent=2))
 elif a.phase=='freeze':freeze(a.spec,a.fixture,a.out,a.commitment,a.expected_commitment_sha)
 else:run(a.freeze,a.auth,a.expected_auth_sha,dict(index=a.index,seat=a.seat,arm=a.arm),a.out)
