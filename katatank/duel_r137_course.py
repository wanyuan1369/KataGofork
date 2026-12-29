"""R137 opt-in single-hero actual virtual-game pipeline. No Baby, no blind, no new official match.
Registration and fixed-root tests are independent of full-course authorization.
"""
import argparse,copy,gzip,hashlib,json,math,os,subprocess,tempfile,time
from pathlib import Path
import numpy as np,torch
from katatank.duel_provenance import identity
from katatank.duel_r137_response_search import Search,Response,response_sources,canon,pubsha,native
from katatank.r137_conditioned_scope import SCHEMA,SOURCE,MARKER,FIELDS,payload_hash,td_hash,authorized,assert_bound,structural,check_td
from katatank.nn_features import ACTIONS,ACTION_COUNT,FEATURE_SCHEMA,encode,root_encode_cache
from katatank.duel_public_copy import fast_public_observation
from katatank.native_arena import NativeArena
from katatank.simultaneous_search import NetworkEvaluator
from katatank.synchronous_training import GraphTable,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.duel_root_prior import compile_at
from katatank.root_prior_search import RootPriorContext,RootPriorConfig
from katatank.root_coverage_profile import EXPERIMENT
from katatank.policy_target_schema import LCB_PROFILE,snapshot,policy_target,validate_targets
from katatank.play_selection_lcb import ChildStats
from katatank.behavior_temperature import sample_behavior,go_temperature
from katatank.checkpoint import load_checkpoint,save_checkpoint,optimizer_digest
from katatank.trajectory import model_fingerprint
from katatank.trainer_step import TrainerStep
from katatank.nn_model import build_model
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.td_targets import build_td,mixture,factors
BASE=Path(os.environ.get('KATATANK_RESEARCH_ROOT','.')).resolve();OUT=BASE/'r137-conditioned-evidence';CP=BASE/'r124-schedule/trained.ckpt';CPSHA='83a948cdff5196753ce1d4cf881144f071b48b39fa58b1ef2e994e0999081f75';FP='b02c43942383a2df82ff14ed8accfcb8576ea34a1756ed77397a679b0fed02c0';R=BASE/'r133-course';PROBE=BASE/'r135-root-profile/registration.json';BUDGET=8;SEED=1371229
H=lambda b:hashlib.sha256(b).hexdigest()
def digest(p):return H(p.read_bytes())
def read(p):return json.loads(p.read_bytes())
def put(p,x):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');os.replace(q,p)
def npz(p,data):
 q=p.with_suffix('.tmp.npz');np.savez_compressed(q,**data);os.replace(q,p)
def load_npz(p):
 with np.load(p,allow_pickle=False) as f:return {k:f[k].item() if f[k].shape==() else f[k].copy() for k in f.files}
def raw_row(p):
 with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}
def arena(plan):return NativeArena(plan['map'],plan['spawns'],['scout','scout'],seed=plan['seed'])
def rootspecs():
 z=read(PROBE);assert z['weight_sha']==CPSHA and z['r133_maps_sha']==digest(R/'maps.json') and z['r133_reg_sha']==digest(R/'registration.json');s=z['roots'][2:4];assert [(x['map'],x['seat'],x['tick']) for x in s]==[(1,0,496),(2,0,484)];return s
def reg():
 assert digest(CP)==CPSHA and FEATURE_SCHEMA=='katatank-public-subcell-v2';code=identity();assert not code['dirty'];source=read(R/'registration.json');assert digest(R/'maps.json')==source['maps_sha'];m=read(R/'maps.json')[1];mp=m['map'];cx,cy=mp['width']/2,mp['height']/2
 # Fixed symmetric authored near-start course in already-used ordinary map. No selected matchup result.
 plan=dict(map=mp,map_sha=m['map_sha'],spawns=[dict(x=cx-23.,y=cy,angle=0.),dict(x=cx+23.,y=cy,angle=math.pi)],seed=SEED,hero=0,initial_types=['scout','scout'],scope='one synthetic near symmetrical setup on previously played map1; changed starting positions, not standard birth or win benchmark; hero may choose any original legal tank in prep; opponent keeps scout')
 from katatank.duel_r132_route import Graph
 g=Graph(mp);assert g.components==1 and all(g.clearance((s['x'],s['y']),(s['x'],s['y']))>16.05 for s in plan['spawns']);a=arena(plan);assert a.tick==0 and a.match.S.maxTick==7200 and all(t.hp==3 for t in a.match.S.tanks[:2]);plan.update(initial_sha=native(a),public_map_sha=H(canon(a.observation(0)[0]['map']).encode()))
 doc=dict(source=code,response_sources=response_sources(),response_source_sha=Response().source_sha,checkpoint_sha=CPSHA,model_fp=FP,feature_schema=FEATURE_SCHEMA,source_r133_registration_sha=digest(R/'registration.json'),source_r133_maps_sha=digest(R/'maps.json'),source_probe_registration_sha=digest(PROBE),fixed_probe_roots=rootspecs(),plan=plan,budget=BUDGET,depth_rule='prep/far1, existing near or public bullets2',root_prior_profile='original temp1.1/noise.25/alpha10.83, independent explicit derived per-root RNG seeds',behavior='original non-LCB weights and .75->.15 half-life19, explicit 15Hz battle tick mapping',cpuct=1.1,target_profile=LCB_PROFILE,coverage=EXPERIMENT,learner='6 steps batch8 PVT only original SGD/lookahead6/SWA96 explicit research_no_lr_warmup fresh optimizer on exact teacher raw weights; seed1371229; receipt/row/TD/ordered indices and teacher fp bound',scope='Exact R136 self-owned public raw response, separate continuous responder audit and one hero visit/LCB/terminal/TD label; measured offline clocks not formal games. No new course unless exact registration SHA separately authorized. No labels until natural original terminal, no Baby/unopened maps/official submission.')
 (OUT/'registration.json').open('x').write(json.dumps(doc,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n');print('REGISTERED',digest(OUT/'registration.json'),code,flush=True)
def registered():
 z=read(OUT/'registration.json');assert z['source']==identity() and not z['source']['dirty'] and z['checkpoint_sha']==digest(CP)==CPSHA and z['response_sources']==response_sources() and z['response_source_sha']==Response().source_sha and z['source_r133_maps_sha']==digest(R/'maps.json') and z['source_r133_registration_sha']==digest(R/'registration.json');return z
def clocks(a):
 if a.tick<60:return 1
 o,_=a.observation(0);me=o['self'];en=next(t for t in o['players'] if t['id']!=me['id']);return 2 if o['bullets'] or math.hypot(me['x']-en['x'],me['y']-en['y'])<=112 else 1
def seeds(tick):k=tick//4;return [137100000+4*k,137100001+4*k,137100002+4*k]
def temp(tick):return go_temperature(halflife=19,early=.75,late=.15,current_turn=max(0,(tick-60)//4),board_x=19,board_y=19)
def build(d):return build_graph(d),(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d)),compile_at(d/'prior')
def model():
 m=load_checkpoint(CP,expected_file_sha256=CPSHA,expected_no_lr_warmup=True).model.eval();assert model_fingerprint(m)==FP;return NetworkEvaluator(m)
def collect_root(a,hero,e,libset,provider,actual_provider,orc):
 g,libs,lib=libset;tick=a.tick;rg=seeds(tick);depth=clocks(a);provider.cache.clear();actual_provider.cache.clear();ts=time.perf_counter_ns();before=native(a);enc=encode(a,hero);opp=1-hero
 with fast_public_observation(True),root_encode_cache(True),GraphTable(g) as table,RootPriorContext(lib,rg[:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx,Search(table,*libs,e,e.fingerprint.encode(),depth,hero=hero,response=provider,root_prior=ctx,root_coverage_profile=EXPERIMENT,policy_target_profile=LCB_PROFILE,cpuct_exploration=1.1) as s:
  v=s.run(a,BUDGET);diag=[];ta=snapshot(s,v,diagnostics=diag);q=np.zeros(ACTION_COUNT,np.float32)
  for k,arm in s.root.arms[hero].items():ss=arm.snapshot(hero,int(v[hero,k]));assert ss['visits']==v[hero,k];q[k]=ss['winLossValueAvg']
  assert v[opp].sum()==0 and not np.any(ta['target_int16'][opp]);d=dict(tick=np.int32(tick),seat=np.int16(hero),search_visits=v[hero],search_q_wl=q,root_wl=np.float64(s.root.stats[hero]['winLossValueAvg']),root_nr=np.float64(s.root.stats[hero]['noResultValueAvg']))
  d.update(zip(('spatial','global_input','legal','cell','prep'),enc));d.update((k,x[hero]) for k,x in ta.items());w=policy_target(d['search_visits'],d['target_weights'],d['target_priors'],d['target_utilities'],d['legal'],d['target_scales'],behavior_weights=True);u=float(np.random.default_rng(rg[2]).random());_,b=sample_behavior(w,d['legal'],temperature=temp(tick),only_below_prob=1.,known_random_variate=u);j=int(b.chosen_index);d['chosen']=np.int16(j)
  tr=dict(tick=tick,before_sha=before,depth=depth,seeds=rg,own_public_sha=pubsha(*a.observation(hero)),root_prior=s.root_prior_trace,joint=[[list(k),int(n)] for k,n in sorted(s.root_joint_visits.items())],offers=list(s.offer_log.values()),edges=list(s.edge_log),lcb=diag,behavior=dict(weights=w.tolist(),u=u,temperature=temp(tick),prob=list(b.normalized_probabilities),chosen=j),opponent_policy_target=None,model_fp=e.fingerprint)
  pair=[-1,-1];pair[hero]=j;expected=native(s.root.children[tuple(pair)].arena)
 ms=(time.perf_counter_ns()-ts)/1e6;ts=time.perf_counter_ns();actual=actual_provider(*a.observation(opp));assert next(o for o in tr['offers'] if o['depth']==0)['raw']==actual['raw'];resp_ms=(time.perf_counter_ns()-ts)/1e6;acts=[None,None];acts[hero]=dict(ACTIONS[j]);acts[opp]=dict(actual['raw']);hp=[float(x.hp) for x in a.match.S.tanks[:2]];em=[0,0];shadows=[]
 if tick>=60 and any(x.get('fire') for x in acts):
  for i in range(2):z=a.clone();_,em[i]=physics(z,acts,i);shadows.append(native(z))
 ev=orc.step(a,acts);assert native(a)==expected and all(x==expected for x in shadows);tr.update(actual_response=actual,actual_joint=acts,after_sha=expected,events=ev,emitted=em,hp_before=hp,hp_after=[float(x.hp) for x in a.match.S.tanks[:2]],teacher_search_ms=ms,responder_ms=resp_ms)
 return {k:np.asarray(v) for k,v in d.items()},tr

def check_record(a,hero,d,tr,e,libset,provider,orc,*,rerun_prior=True):
 if set(d)!=FIELDS or tr.get('opponent_policy_target') is not None or tr['tick']!=a.tick or int(d['tick'])!=a.tick or int(d['seat'])!=hero or native(a)!=tr['before_sha'] or tr['model_fp']!=e.fingerprint:raise ValueError('R137 actual root/one-seat identity')
 opp=1-hero;ob,co=a.observation(hero)
 if pubsha(ob,co)!=tr['own_public_sha'] or any(not np.array_equal(d[k],v) for k,v in zip(('spatial','global_input','legal','cell','prep'),encode(a,hero))):raise ValueError('R137 public feature mismatch')
 visits=np.zeros(ACTION_COUNT,np.int32);seen=set()
 for pair,n in tr['joint']:
  if len(pair)!=2 or pair[opp]!=-1 or pair[hero]<0 or pair[hero]>=ACTION_COUNT or not d['legal'][pair[hero]] or type(n)!=int or n<=0 or tuple(pair) in seen:raise ValueError('R137 own response-joint ledger')
  seen.add(tuple(pair));visits[pair[hero]]+=n
 if not np.array_equal(visits,d['search_visits']) or visits.sum()!=BUDGET or not np.array_equal(d['target_weights'],visits) or not np.array_equal(d['target_weight_sq'],visits) or not np.allclose(d['search_q_wl'],d['target_utilities'],atol=1e-6,rtol=0):raise ValueError('R137 raw/backed visit statistics')
 children=[ChildStats(int(visits[k]),int(visits[k]),float(d['target_weights'][k]),float(d['target_weight_sq'][k]),float(d['target_utilities'][k]),float(d['target_utility_sq'][k]),0.,0.) for k in np.flatnonzero(visits)]
 target,norm=policy_target(visits,d['target_weights'],d['target_priors'],d['target_utilities'],d['legal'],d['target_scales'],lcb=True,lcb_children=children,seat=hero)
 if not np.array_equal(target,d['target_int16']) or not np.array_equal(norm,d['target_normalized']):raise ValueError('R137 original LCB target mismatch')
 if seeds(a.tick)!=tr['seeds'] or clocks(a)!=tr['depth']:raise ValueError('R137 registered root schedule')
 if rerun_prior:
  _,p=e(a.clone());p=np.asarray(p,dtype=np.float64);p/=p.sum(1,keepdims=True)
  with RootPriorContext(libset[2],tr['seeds'][:2],RootPriorConfig(1.1,True,10.83,.25)) as ctx:
   y,z=ctx.apply(a,p)
  if z!=tr['root_prior'] or not np.array_equal(y[hero],d['target_priors']):raise ValueError('R137 prior provenance')
 w=policy_target(visits,d['target_weights'],d['target_priors'],d['target_utilities'],d['legal'],d['target_scales'],behavior_weights=True);u=float(np.random.default_rng(tr['seeds'][2]).random());_,bf=sample_behavior(w,d['legal'],temperature=temp(a.tick),only_below_prob=1.,known_random_variate=u);j=int(bf.chosen_index)
 if tr['behavior']!=dict(weights=w.tolist(),u=u,temperature=temp(a.tick),prob=list(bf.normalized_probabilities),chosen=j) or j!=int(d['chosen']):raise ValueError('R137 behavior provenance')
 provider.cache.clear();nodes={(native(a),0):a.clone()};offers={(x['node_sha'],x['depth']):x for x in tr['offers']};used=set();used_edges=set()
 for edge in tr['edges']:
  key=(edge['parent_sha'],edge['parent_depth']);n=nodes.get(key)
  if n is None or key not in offers or (key,edge['hero_action']) in used_edges:raise ValueError('R137 response edge parent or duplicate')
  used_edges.add((key,edge['hero_action']));actual=provider(*n.observation(opp));offer=dict(node_sha=key[0],depth=key[1],tick=n.tick,**actual)
  if offers[key]!=offer or edge['response_raw']!=actual['raw'] or edge['response_public_sha']!=actual['public_sha']:raise ValueError('R137 exact public response mismatch')
  used.add(key);k=edge['hero_action'];legal=encode(n,hero)[2]
  if not 0<=k<ACTION_COUNT or not legal[k]:raise ValueError('R137 illegal hero edge')
  acts=[None,None];acts[hero]=ACTIONS[k];acts[opp]=actual['raw'];z=n.clone();z.advance(acts)
  if edge['child_depth']!=key[1]+1 or native(z)!=edge['child_sha']:raise ValueError('R137 original C child mismatch')
  nodes[(native(z),edge['child_depth'])]=z
 if used!=set(offers) or len(offers)!=len(tr['offers']) or set(k[1] for k in used_edges if k[0]==(native(a),0))!=set(np.flatnonzero(visits)):raise ValueError('R137 root edge coverage')
 actual=provider(*a.observation(opp));acts=[None,None];acts[hero]=ACTIONS[j];acts[opp]=actual['raw']
 if actual!=tr['actual_response'] or acts!=tr['actual_joint'] or [float(x.hp) for x in a.match.S.tanks[:2]]!=tr['hp_before']:raise ValueError('R137 actual joint response')
 em=[0,0]
 if a.tick>=60 and any(x.get('fire') for x in acts):
  for i in range(2):z=a.clone();_,em[i]=physics(z,acts,i)
 ev=orc.step(a,acts)
 if native(a)!=tr['after_sha'] or em!=tr['emitted'] or ev!=tr['events'] or [float(x.hp) for x in a.match.S.tanks[:2]]!=tr['hp_after']:raise ValueError('R137 actual original C state/event')
 return len(used_edges)
def fail(fn):
 try:fn()
 except (ValueError,AssertionError) as e:return type(e).__name__+':'+str(e)
 raise RuntimeError('R137 negative accepted')
def restore(spec):
 m=read(R/'maps.json')[spec['map']];p=R/'part1'/f"{spec['map']}-{spec['seat']}-route-graph/trace.json.gz";assert digest(p)==spec['trace_sha'];t=json.load(gzip.open(p,'rt'));a=NativeArena(m['map'],m['spawns'],m['types'],seed=m['seed']);root=None
 for (tick,acts),q in zip(t['tape'],t['funnel'],strict=True):
  assert tick==a.tick==q['tick'];root=a.clone() if tick==spec['tick'] else root;a.advance(acts);assert native(a)==q['after_sha']
 assert a.terminal and native(a)==spec['source_terminal_sha'] and root is not None and native(root)==spec['root_sha'];return root
def probe():
 r=registered();e=model();p=OUT/'probe';p.mkdir(exist_ok=False);f=[]
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp);ls=build(path);orc=Oracle(path)
  for i,a in enumerate([arena(r['plan'])]+[restore(s) for s in r['fixed_probe_roots']]):
   before=a.clone();d,tr=collect_root(a,0,e,ls,Response(),Response(),orc);z=before.clone();edges=check_record(z,0,d,tr,e,ls,Response(),orc);assert native(z)==native(a)
   n={};bad=copy.deepcopy(tr);bad['edges'][0]['response_raw']={'move':.123,'turn':0.,'fire':False} if before.tick>=60 else {'tankType':'heavy'};n['wrong_response']=fail(lambda:check_record(before.clone(),0,d,bad,e,ls,Response(),orc))
   bad=copy.deepcopy(d);bad['target_int16'][int(d['chosen'])]+=1;n['tampered_lcb']=fail(lambda:check_record(before.clone(),0,bad,tr,e,ls,Response(),orc))
   bad=copy.deepcopy(d);bad['search_visits'][int(d['chosen'])]+=1;n['tampered_visits']=fail(lambda:check_record(before.clone(),0,bad,tr,e,ls,Response(),orc))
   bad=copy.deepcopy(tr);bad['opponent_policy_target']=[1]*37;n['opponent_fake_label']=fail(lambda:check_record(before.clone(),0,d,bad,e,ls,Response(),orc))
   npz(p/f'{i}.npz',d);put(p/f'{i}.json',tr);f.append(dict(tick=int(d['tick']),own_visits=int(d['search_visits'].sum()),multi=int((d['search_visits']>0).sum()),processed=int((d['target_int16']>0).sum()),opponent_labels=None,chosen=int(d['chosen']),actual_joint=tr['actual_joint'],edges=edges,raw_responses=sum(x['used_raw'] for x in tr['offers']),offers=len(tr['offers']),search_ms=tr['teacher_search_ms'],response_ms=tr['responder_ms'],negative=n,row_sha=digest(p/f'{i}.npz'),trace_sha=digest(p/f'{i}.json')));print('PROBE',f[-1],flush=True)
 put(p/'report.json',dict(reg_sha=digest(OUT/'registration.json'),facts=f,scope='one real prep root and two fixed already-known near roots, each 8 real visits; no terminal/TD output or new game. All edges/actual action replay checked.'))

def game(approval,max_roots):
 r=registered();rs=digest(OUT/'registration.json')
 if approval!=rs:raise ValueError('R137 explicit exact course approval required')
 p=OUT/'game';p.mkdir(exist_ok=True);a=arena(r['plan']);assert native(a)==r['plan']['initial_sha'];e=model();c=0
 while (p/f'{c}.json').exists():
  tr=read(p/f'{c}.json');assert tr['row_sha']==digest(p/f'{c}.npz') and a.tick==tr['tick'] and native(a)==tr['before_sha'];a.advance(tr['actual_joint']);assert native(a)==tr['after_sha'];c+=1
 if (p/f'{c}.npz').exists():raise ValueError('R137 orphan row; preserve and review')
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp);ls=build(path);orc=Oracle(path);rp=Response();ap=Response();start=c
  while not a.terminal and (max_roots is None or c-start<max_roots):
   d,tr=collect_root(a,r['plan']['hero'],e,ls,rp,ap,orc);npz(p/f'{c}.npz',d);tr['row_sha']=digest(p/f'{c}.npz');put(p/f'{c}.json',tr);c+=1;put(p/'progress.json',dict(registered_sha=rs,roots=c,tick=a.tick,state_sha=native(a),terminal=a.terminal));print('GAME',c,a.tick,tr['actual_joint'],tr['hp_after'],tr['teacher_search_ms'],tr['responder_ms'],flush=True)
 if a.terminal:put(p/'natural-terminal.json',dict(registration_sha=rs,roots=c,tick=a.tick,terminal_sha=native(a),points=[a.scores()[0][i] for i in range(2)],hp=[float(t.hp) for t in a.match.S.tanks[:2]]))
 else:print('INCOMPLETE NO TD',c,a.tick,flush=True)

def verify():
 r=registered();rs=digest(OUT/'registration.json');p=OUT/'game';end=read(p/'natural-terminal.json');assert end['registration_sha']==rs;a=arena(r['plan']);e=model();hero=r['plan']['hero'];rows=[];total_edges=0;refs=[];time_teacher=[];time_resp=[];events=[];shots=[0,0]
 with tempfile.TemporaryDirectory() as tmp:
  path=Path(tmp);ls=build(path);orc=Oracle(path);rp=Response()
  for i in range(end['roots']):
   f=p/f'{i}.npz';z=p/f'{i}.json';tr=read(z);assert tr['row_sha']==digest(f);d=raw_row(f);total_edges+=check_record(a,hero,d,tr,e,ls,rp,orc);rows.append(d);refs.append(dict(row_sha=digest(f),trace_sha=digest(z)));time_teacher.append(tr['teacher_search_ms']);time_resp.append(tr['responder_ms']);events.extend(tr['events']);shots=[x+y for x,y in zip(shots,tr['emitted'])]
  assert a.terminal and native(a)==end['terminal_sha'] and a.tick==end['tick'] and end['points']==[a.scores()[0][i] for i in range(2)]
  data={k:np.stack([d[k] for d in rows]) for k in FIELDS};data.update(schema=SCHEMA,source=SOURCE,hero_seat=hero,terminal_points=np.asarray(end['points'],np.float32),target_profile=LCB_PROFILE,target_cpuct=1.1,target_coverage_profile=EXPERIMENT,**{MARKER:rs});validate_targets(data)
  wl=(np.clip(data['root_wl'],-1,1)+1)/2;v=np.column_stack((wl,1-wl,np.zeros_like(wl)));pt=end['points'][hero]/100;v=np.vstack((v,[pt,1-pt,0.]));tdlib=build_td(path/'td');td=np.stack([[mixture(tdlib,v,i,f) for f in factors(361)] for i in range(len(wl))]);check_td(data,td)
 n=len(rows);rng=np.random.default_rng(SEED);order=np.concatenate([rng.permutation(n) for _ in range(math.ceil(48/n))])[:48].reshape(6,8).tolist();npz(OUT/'learner.npz',data);np.save(OUT/'td.npy',td);rec=dict(schema='r137-terminal-replay-receipt-v1',source=r['source'],registration_sha=rs,terminal_points=end['points'],natural_terminal=True,end_tick=end['tick'],terminal_sha=end['terminal_sha'],rows=n,refs=refs,edges_replayed=total_edges,response_source=r['response_source_sha'],payload_sha=payload_hash(data),td_sha=td_hash(td),learner_file_sha=digest(OUT/'learner.npz'),td_file_sha=digest(OUT/'td.npy'),learner_initial_fp=FP,learner_schedule=order,learner_bounded_unique_rows=len(set(sum(order,[]))),actual_shots=shots,events=events,teacher_peak_ms=max(time_teacher),teacher_over100=sum(x>100 for x in time_teacher),responder_peak_ms=max(time_resp),responder_over100=sum(x>100 for x in time_resp),scope='producer exact root/response/edge/behavior/terminal original C replay and actual raw search evidence; no all-root independent search rerun, no opponent policy label. One synthetic near-start offline game does not show strength. Exact external receipt SHA required before learner.')
 put(OUT/'terminal-receipt.json',rec);print('NATURAL RECEIPT',digest(OUT/'terminal-receipt.json'),rec['rows'],rec['end_tick'],rec['terminal_points'],flush=True)

def train(approval):
 registered();p=OUT/'terminal-receipt.json';r=read(p)
 if digest(p)!=approval or digest(OUT/'learner.npz')!=r['learner_file_sha'] or digest(OUT/'td.npy')!=r['td_file_sha']:raise ValueError('R137 fixed external verified receipt')
 d=load_npz(OUT/'learner.npz');td=np.load(OUT/'td.npy',allow_pickle=False);e=model();m=build_model('b2c16');m.load_state_dict(e.model.state_dict());t=TrainerStep(m,8,swa_period=96,research_no_lr_warmup=True);assert model_fingerprint(t.model)==FP and t.state['global_step_samples']==0 and not t.optimizer.state
 before={k:v.detach().clone() for k,v in m.state_dict().items()};before_opt=optimizer_digest(t.optimizer.state_dict());logs=[];neg={}
 with authorized(p,approval,d,td) as x:
  ids=np.asarray(r['learner_schedule'][0]);bad=copy.deepcopy(d);bad['spatial'].flat[0]+=1;neg['feature']=fail(lambda:assert_bound(bad,td,ids));bad=td.copy();bad.flat[0]+=.01;neg['TD']=fail(lambda:assert_bound(d,bad,ids));bad=copy.deepcopy(d);bad['target_int16'].flat[0]+=1;neg['target']=fail(lambda:assert_bound(bad,td,ids));neg['wrong_order']=fail(lambda:assert_bound(d,td,ids[::-1]));
  for ids in r['learner_schedule']:
   met=t.step(d,td,np.asarray(ids));assert all(math.isfinite(met[k]) for k in ['loss_sum','policy_loss_sum','value_loss_sum','td_loss_sum']);logs.append(met);print('TRAIN',met['samples'],met['loss_sum'],flush=True)
  assert x['cursor']==6
 t.state['tank_r137_terminal_receipt_sha']=approval;changed=sum(not torch.equal(before[k],v) for k,v in m.state_dict().items());assert changed>0 and optimizer_digest(t.optimizer.state_dict())!=before_opt and t.state['global_step_samples']==48 and t.optimizer.state
 ck=OUT/'trained.ckpt';save_checkpoint(t,ck,'b2c16');again=load_checkpoint(ck,expected_file_sha256=digest(ck),expected_no_lr_warmup=True);assert model_fingerprint(again.model)==model_fingerprint(t.model) and optimizer_digest(again.optimizer.state_dict())==optimizer_digest(t.optimizer.state_dict())
 put(OUT/'training-report.json',dict(receipt_sha=approval,real_steps=6,samples=48,changed_model_tensors=changed,optimizer_slots=len(t.optimizer.state),optimizer_before=before_opt,optimizer_after=optimizer_digest(t.optimizer.state_dict()),checkpoint_sha=digest(ck),fresh_fp=FP,final_fp=model_fingerprint(t.model),metrics=logs,negative=neg,scope='six real original PVT updates and resume proof only, not competition improvement.'));print('TRAINED',digest(ck),changed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=('register','probe','game','verify','train'));p.add_argument('--approval-sha');p.add_argument('--max-roots',type=int);q=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
 if q.phase=='register':reg()
 elif q.phase=='probe':probe()
 elif q.phase=='game':game(q.approval_sha,q.max_roots)
 elif q.phase=='verify':verify()
 else:train(q.approval_sha)
