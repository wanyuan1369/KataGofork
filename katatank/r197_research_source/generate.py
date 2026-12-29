"""R197 private offline GAME generation: full natural 2P, true variable-cap search, no raw opponent labels."""
import pathlib,json,os,sys,math,time,hashlib,subprocess,ctypes,tempfile,collections,itertools
import numpy as np,torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
os.environ.update(KATATANK_ACTION_PROFILE='grid97-v1',KATATANK_FIRE_PROFILE='locked-flight-2p-v3',KATATANK_FEATURE_PROFILE='subcell-v2')
P=pathlib.Path(__file__).resolve().parent;W=P.parent;SRC=W/'R160-code';sys.path[:0]=[str(SRC),str(SRC/'python')]
from katatank.native_arena import NativeArena
from katatank.referee_build import ARCHIVE,ARCHIVE_SHA,SOURCE_SHA,load
from katatank.duel_r150_response_search import Search as RawSearch,Response,response_sources,pubsha,native
from katatank.duel_r132_route import Graph,frame_motion
from katatank.duel_wall_motion_features import walls_from
from katatank.duel_flight_oracle import compiler
from katatank.duel_event_oracle import Oracle
from katatank.duel_fire_funnel import physics
from katatank.nn_features import ACTIONS,ACTION_COUNT,ACTION_SCHEMA,FEATURE_SCHEMA,encode,root_encode_cache
from katatank.duel_public_copy import fast_public_observation
from katatank.synchronous_training import GraphTable,build_graph,build_node_stats,build_puct,build_fpu,build_selection,build_recompute
from katatank.root_prior_search import RootPriorContext,RootPriorConfig,RootPriorSimultaneousSearch
from katatank.root_coverage_profile import EXPERIMENT,BASELINE
from katatank.policy_target_schema import LCB_PROFILE,snapshot,policy_target
from katatank.behavior_temperature import sample_behavior,go_temperature
from katatank.checkpoint import load_checkpoint
from katatank.trajectory import model_fingerprint
from katatank.simultaneous_search import NetworkEvaluator
from katatank.nn_model import forward
from katatank.td_targets import build_td,mixture,factors
CHEAP=2;FULL=12;PROB=.75;DEPTH=1;AREA=361;MAXROOTS=1800
FIRE=np.array([bool(a.get('fire'))for a in ACTIONS]);assert ACTION_COUNT==97
def sha(b):return hashlib.sha256(b).hexdigest()
def H(p):return sha(pathlib.Path(p).read_bytes())
def cb(q):return json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(p):return json.loads(pathlib.Path(p).read_bytes())
def dump(p,q):
 p=pathlib.Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(q,indent=2,allow_nan=False));os.replace(t,p)
def save(p,d):
 p=pathlib.Path(p);t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**d);os.replace(t,p)
def git(x):return subprocess.check_output(['git','-C',str(SRC),'rev-parse',x],text=True).strip()
assert git('HEAD')=='c3e343fcc13ecf7ef29aaa11aa3cc06452e04866' and not subprocess.check_output(['git','-C',str(SRC),'diff','HEAD','--'],text=True)
priorlib=W/'r182c-cache/locked-root-prior.so';LOCK='efcf293da195d08b710009e30637fd2a6ef67fa4e0b707433d6e0a45647f9972';assert H(priorlib)==LOCK
PUBLIC_HOLD=W/'R197-final-holdout-control/public-commitment.json'
assert H(PUBLIC_HOLD)=='85ad4291f926f2e365017a6ad8b8fd600a2cc6c7be551823275a2c3bd2bbfe73'
P0=W/'r148-grid97/trained.ckpt';P0SHA='361c6cda54771e233cdcb86387347b5e7030ba5e24440d7429f2d90844968fee';P0FP='c212175219b3769b181ccf1b26562aaec9b3a4e496ea9c1b39451d74e8699ed9'
assert H(P0)==P0SHA
rand_sources=['rand.cpp','rand_helpers.cpp','global.cpp','hash.cpp','sha2.cpp','md5.cpp','timer.cpp','datetime.cpp']
source=dict(commit=git('HEAD'),tree=git('HEAD^{tree}'),script_sha=H(pathlib.Path(__file__)),response_sources=response_sources(),prior_library_sha=LOCK,referee_archive=ARCHIVE_SHA,referee_c=SOURCE_SHA['referee.c'],rand_sources={k:H(SRC/'cpp/core'/k)for k in rand_sources+['rand.h']},original_play_sha=H(SRC/'cpp/program/play.cpp'),original_cfg_sha=H(SRC/'cpp/configs/training/selfplay1.cfg'))
RAND_WRAPPER=r'''
#include "core/rand.h"
#include <stdint.h>
extern "C" __attribute__((visibility("default"))) int kt197(uint64_t seed,int n,double *out) {
 try { Rand a(seed),b(seed); for(int i=0;i<n;i++){out[i]=a.nextDouble(); if((out[i]<.75)!=b.nextBool(.75))return 1;} return 0; }catch(...){return 2;}
}
'''
def build_rand(d):
 d=pathlib.Path(d);d.mkdir(exist_ok=True,parents=True);cpp=d/'cap_rand.cpp';cpp.write_text(RAND_WRAPPER);lib=d/'cap_rand.so'
 args=['g++','-std=c++17','-O2','-fPIC','-fvisibility=hidden','-ffunction-sections','-fdata-sections','-shared','-Wl,--gc-sections','-Wl,-z,defs','-I',str(SRC/'cpp'),str(cpp),*[str(SRC/'cpp/core'/k)for k in rand_sources],'-o',str(lib)]
 subprocess.run(args,check=True);a=ctypes.CDLL(str(lib));a.kt197.argtypes=[ctypes.c_uint64,ctypes.c_int,ctypes.POINTER(ctypes.c_double)];a.kt197.restype=ctypes.c_int
 return a,dict(wrapper_sha=H(cpp),lib_sha=H(lib),args=args)
def draw(lib,seed,n=MAXROOTS):
 b=(ctypes.c_double*n)();assert lib.kt197(seed,n,b)==0;x=np.asarray(b,dtype=np.float64).copy();assert ((x>=0)&(x<1)).all();return x
def stream(lib,key):
 cap=draw(lib,key['cap_seed']);b0=draw(lib,key['behavior_seeds'][0]);b1=draw(lib,key['behavior_seeds'][1]);return cap,b0,b1
def config(j,draw):
 cheap=bool(draw<PROB);return dict(cheap=cheap,base_weight=0. if cheap else 1.,budget=CHEAP if cheap else FULL,depth=DEPTH,noise=not cheap,root_temperature=1. if cheap else go_temperature(halflife=19,early=1.25,late=1.1,current_turn=j,board_x=19,board_y=19),behavior_temperature=go_temperature(halflife=19,early=.75,late=.15,current_turn=j,board_x=19,board_y=19),coverage=BASELINE if cheap else EXPERIMENT,cpuct=1.1,root_fpu_reduction=.2 if cheap else 0.)
def arena(row):return NativeArena(row['map'],row['spawns'],row['types'],seed=row['seed'])
def rectangle(cols,rows,cs,walls_edges,extra):
 w,h=cols*cs,rows*cs;pts=[(0,0),(w,0),(w,h),(0,h)]
 walls=[dict(x1=x,y1=y,x2=u,y2=v,border=True)for (x,y),(u,v) in zip(pts,pts[1:]+pts[:1])];walls.extend(dict(x1=x,y1=y,x2=u,y2=v,border=False)for x,y,u,v in extra)
 n=cols*rows
 def neigh(k):
  x,y=k%cols,k//cols;return [j for j in (k-1 if x else -1,k+1 if x<cols-1 else -1,k-cols if y else -1,k+cols if y<rows-1 else -1)if j>=0]
 for a,b in sorted(walls_edges):
  x,y=a%cols,a//cols
  if b==a+1:xx=(x+1)*cs;walls.append(dict(x1=xx,y1=y*cs,x2=xx,y2=(y+1)*cs,border=False))
  else:yy=(y+1)*cs;walls.append(dict(x1=x*cs,y1=yy,x2=(x+1)*cs,y2=yy,border=False))
 nodes=[dict(id=k,x=(k%cols+.5)*cs,y=(k//cols+.5)*cs,neighbors=neigh(k))for k in range(n)]
 cx,cy=w/2,h/2;center=sorted(sorted(range(n),key=lambda k:(math.hypot(nodes[k]['x']-cx,nodes[k]['y']-cy),k))[:4])
 mp=dict(mapVersion='r197-own-generated-course-v1',cols=cols,rows=rows,cellSize=cs,width=w,height=h,shape='rectangle',outline=[dict(x=x,y=y)for x,y in pts],walls=walls,nodes=nodes,centerNodes=center,cells=[],bulletRadius=5,perTypeBulletRadius=True)
 gg=Graph(mp)
 for q in nodes:q['neighbors']=[j for j,z in gg.adj[q['id']]]
 g=Graph(mp);assert g.components==1 and all(z['accepted']for z in g.edge_records)
 return mp,g
def make_map(gen,i):
 seed=1970100+gen*1000+i*17;rng=np.random.default_rng(seed)
 if i<2:
  cols,rows,cs=18,12,96;n=cols*rows
  def adj(k):
   x,y=k%cols,k//cols;return [j for j in (k-1 if x else -1,k+1 if x<cols-1 else -1,k-cols if y else -1,k+cols if y<rows-1 else -1)if j>=0]
  all_edges={(k,j)for k in range(n)for j in adj(k)if k<j};seen={int(rng.integers(n))};stack=list(seen);opened=set()
  while stack:
   a=stack[-1];nbs=sorted(set(adj(a))-seen)
   if not nbs:stack.pop();continue
   b=int(rng.choice(nbs));opened.add(tuple(sorted((a,b))));seen.add(b);stack.append(b)
  for t in sorted(all_edges-opened):
   if rng.random()<.45:opened.add(t)
  center={5*cols+8,5*cols+9,6*cols+8,6*cols+9};opened|={t for t in all_edges if t[0]in center and t[1]in center}
  mp,g=rectangle(cols,rows,cs,all_edges-opened,[]);corners=((0,n-1),(cols-1,n-cols))[i];sp=[dict(x=g.p[k][0],y=g.p[k][1],angle=math.atan2(mp['height']/2-g.p[k][1],mp['width']/2-g.p[k][0]))for k in corners];types=['scout','cruiser']if i==0 else ['heavy','assault'];tier='ordinary-authored'
 else:
  # Distinct preassigned compact/mid layouts. Only noncentral walls, never choose by outcome.
  cols,rows,cs=((7,5,64),(8,5,64),(7,6,64),(9,5,64))[gen*2+i-2]
  extra=[(cs,cs,cs,2*cs),( (cols-2)*cs,(rows-2)*cs,(cols-1)*cs,(rows-2)*cs )]
  if i==3:extra.append((2*cs,0,2*cs,cs))
  mp,g=rectangle(cols,rows,cs,set(),extra);cx,cy=mp['width']/2,mp['height']/2
  dist=(54.+gen*8)if i==2 else(136.+gen*12);theta=.12 if i==2 else -.38
  dx,dy=dist/2*math.cos(theta),dist/2*math.sin(theta)
  sp=[dict(x=cx-dx,y=cy-dy,angle=theta+.08),dict(x=cx+dx,y=cy+dy,angle=theta+math.pi-.08)]
  types=['scout','sniper']if i==2 else ['barrage','cruiser'];tier='authored-near-mid'
 assert min(g.clearance((s['x'],s['y']),(s['x'],s['y']))for s in sp)>16.05
 row=dict(generation=gen,index=i,map=mp,map_sha=sha(cb(mp)),spawns=sp,types=types,seed=seed,tier=tier,board_area=mp['cols']*mp['rows'],effective_area=AREA)
 a=arena(row);row.update(initial_state_sha=native(a),graph_nodes=len(g.p),graph_edges=len(g.edge_records),spawn_distance=math.hypot(sp[0]['x']-sp[1]['x'],sp[0]['y']-sp[1]['y']))
 return row
def key_for(row,kind,hero):
 gen,i=row['generation'],row['index'];j=i*3+(0 if kind=='self'else hero+1);base=197100000+gen*1000000+j*10000
 return dict(generation=gen,index=i,ordinal=j,key=f'g{gen}-{i}-{kind}'+(''if hero is None else f'-{hero}'),kind=kind,hero=hero,map_sha=row['map_sha'],seed=row['seed'],cap_seed=base+1,behavior_seeds=[base+2,base+3],prior_seed_base=base+100)
def open_producer(path,expected_sha,expected_kind=None,expected_fp=None):
 assert H(path)==expected_sha
 t=load_checkpoint(path,expected_file_sha256=expected_sha,expected_no_lr_warmup=False)
 swa=t.swa_model is not None and int(t.swa_model.n_averaged)>0;kind='swa'if swa else'raw';model=(t.swa_model.module if swa else t.model).eval();fp=model_fingerprint(model)
 if expected_kind is not None:assert kind==expected_kind and fp==expected_fp
 identity=dict(checkpoint_sha=expected_sha,producer_kind=kind,model_fp=fp,raw_model_fp=model_fingerprint(t.model),swa_model_fp=None if t.swa_model is None else model_fingerprint(t.swa_model),swa_n=0 if t.swa_model is None else int(t.swa_model.n_averaged),samples=t.state['global_step_samples'])
 return NetworkEvaluator(model),identity
def libs(d):return build_graph(d),(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
def model_raw(e,enc):
 with torch.inference_mode():
  arrays=[torch.from_numpy(np.stack(z))for z in zip(*enc)];lo,val,_=forward(e.model,*arrays);p=torch.softmax(lo[:,0],dim=1).numpy().copy();v=torch.softmax(val,dim=1).numpy().copy();logits=lo[:,0].numpy().copy()
 return p,v,logits
def row_id(key,producer,tick,seat,root):
 return sha(cb(dict(scope='R197-generation-row-v1',generation=key['generation'],game=key['key'],map=key['map_sha'],seed=key['seed'],seat=seat,tick=tick,producer=producer,root=root)))
def hp(a):return [float(x.hp)for x in a.match.S.tanks[:2]]
def collect(a,row,key,producer,e,ls,rng,orc,rp,ap):
 tick=a.tick;j=tick//4;root=native(a);cfg=config(j,float(rng[0][j]));seeds=[key['prior_seed_base']+2*j+s for s in (0,1)];seats=(0,1)if key['kind']=='self'else(key['hero'],);st=time.perf_counter_ns()
 if rp is not None:rp.cache.clear();ap.cache.clear()
 with fast_public_observation(True),root_encode_cache(True),GraphTable(ls[0])as tab,RootPriorContext(str(priorlib),seeds,RootPriorConfig(cfg['root_temperature'],cfg['noise'],10.83,.25))as ctx:
  cls=RootPriorSimultaneousSearch if key['kind']=='self'else RawSearch;kw={}if key['kind']=='self'else dict(hero=key['hero'],response=rp)
  with cls(tab,*ls[1],e,e.fingerprint.encode(),DEPTH,root_prior=ctx,root_coverage_profile=cfg['coverage'],policy_target_profile=LCB_PROFILE,cpuct_exploration=cfg['cpuct'],**kw)as s:
   s.fp.rootFpuReductionMax=cfg['root_fpu_reduction'];assert s.fp.fpuReductionMax==.2 and s.fp.rootFpuLossProp==s.fp.fpuLossProp
   enc=[encode(a,i)for i in (0,1)];rawpolicy,rawvalue,logits=model_raw(e,enc);v=s.run(a,cfg['budget']);diag=[];ta=snapshot(s,v,diagnostics=diag);trace=s.root_prior_trace
   assert trace['library_sha256']==LOCK and len(trace['seats'])==2
   assert sum(s.root_joint_visits.values())==cfg['budget'] and all(int(v[i].sum())==(cfg['budget']if i in seats else 0)for i in (0,1))
   rows=[];actions=[None,None];behavior={}
   for i in seats:
    en=enc[i];mask=en[2];q=np.zeros(ACTION_COUNT,np.float32)
    for k,arm in s.root.arms[i].items():q[k]=arm.snapshot(i,int(v[i,k]))['winLossValueAvg']
    assert np.allclose(rawpolicy[i].astype(np.float64)/rawpolicy[i].sum(dtype=np.float64),trace['seats'][i]['raw_normalized'],rtol=0,atol=1e-8)
    if cfg['cheap']:assert np.array_equal(ta['target_priors'][i],trace['seats'][i]['raw_normalized']) and trace['seats'][i]['noise_call'] is None
    d=dict(tick=np.int32(tick),seat=np.int16(i),search_visits=v[i],search_q_wl=q,root_value_wl=np.float64(s.root.stats[i]['winLossValueAvg']),root_value_nr=np.float64(s.root.stats[i]['noResultValueAvg']),raw_policy=rawpolicy[i],raw_value_prob=rawvalue[i],masked_policy_logits=np.where(mask,logits[i],0.).astype(np.float32),budget=np.int16(cfg['budget']),base_weight=np.float64(cfg['base_weight']),cheap=np.bool_(cfg['cheap']),target_coverage_profile=np.asarray(cfg['coverage']),target_cpuct=np.float64(cfg['cpuct']),source_kind=np.asarray(key['kind']),row_id=np.asarray(row_id(key,producer,tick,i,root)))
    d.update(zip(('spatial','global_input','legal','cell','prep'),en));d.update((k,x[i])for k,x in ta.items())
    w=policy_target(v[i],d['target_weights'],d['target_priors'],d['target_utilities'],mask,d['target_scales'],behavior_weights=True);u=float(rng[i+1][j]);_,be=sample_behavior(w,mask,temperature=cfg['behavior_temperature'],only_below_prob=1.,known_random_variate=u);k=int(be.chosen_index);assert v[i,k]>0 and mask[k];d.update(behavior_weights=w,chosen=np.int16(k));behavior[str(i)]=dict(weights=w.tolist(),u=u,prob=list(be.normalized_probabilities),chosen=k);actions[i]=dict(ACTIONS[k]);rows.append(d)
   joint=[[list(z),int(n)]for z,n in sorted(s.root_joint_visits.items())];children=[dict(pair=list(k),child_sha=native(child.arena))for k,child in sorted(s.root.children.items())];offers=[]if key['kind']=='self'else list(s.offer_log.values());edges=[]if key['kind']=='self'else list(s.edge_log)
 ms=(time.perf_counter_ns()-st)/1e6;res_ms=0.;offer=None;now=time.perf_counter_ns()
 if key['kind']=='raw':
  opp=1-key['hero'];offer=ap(*a.observation(opp));actions[opp]=offer['raw'];assert next(z for z in offers if z['depth']==0)['raw']==offer['raw'];res_ms=(time.perf_counter_ns()-now)/1e6
 # Actual original C, independently instrumented event oracle and emission-count duplicate.
 pre=hp(a);storm0=list(a.match.S.stormHits[:2]);em=[]
 for i in (0,1):b=a.clone();_,n=physics(b,actions,i);em.append(n)
 if tick>=60:shadow,frames=frame_motion(a,actions,walls_from(a.observation(0)[0]))
 else:shadow=None;frames=[]
 events=orc.step(a,actions);assert native(b)==native(a) and (shadow is None or native(shadow)==native(a))
 ids=[-1,-1]
 for d in rows:ids[int(d['seat'])]=int(d['chosen'])
 match=next((z['child_sha']for z in children if z['pair']==ids),None)
 if key['kind']=='raw':assert match==native(a)
 if match is not None:assert match==native(a)
 tr=dict(tick=tick,before_sha=root,after_sha=native(a),public_sha=None,cap_draw=float(rng[0][j]),config=cfg,prior_seeds=seeds,root_prior=trace,joint=joint,children=children,offers=offers,edges=edges,lcb=diag,behavior=behavior,chosen_ids=ids,actual_joint=actions,actual_joint_visited=match is not None,actual_response=offer,events=events,emitted=em,hp_before=pre,hp_after=hp(a),storm_before=storm0,storm_after=list(a.match.S.stormHits[:2]),frames=frames,search_ms=ms,response_ms=res_ms,real_seats=list(seats))
 # Explicit public digests reconstructed from caller pre-state in run/fixture.
 return {k:np.stack([d[k]for d in rows])for k in rows[0]},tr
def td_encode(rows,points,dll):
 d={k:np.concatenate([x[k]for x in rows],axis=0)for k in rows[0]};td=np.empty((len(d['seat']),3,3),np.float32)
 assert len(set(d['row_id'].tolist()))==len(td)
 for s in np.unique(d['seat']):
  ii=np.flatnonzero(d['seat']==s);assert np.array_equal(d['tick'][ii],np.arange(len(ii))*4)
  wl=d['root_value_wl'][ii];nr=d['root_value_nr'][ii];assert np.all(abs(nr)<1e-7)
  w=(np.clip(wl,-1,1)+1)/2;seq=np.column_stack((w,1-w,np.zeros_like(w)));pt=points[int(s)]/100.;seq=np.vstack((seq,[pt,1-pt,0.]))
  for j,k in enumerate(ii):
   for z,f in enumerate(factors(AREA)):td[k,z]=mixture(dll,seq,j,f)
 d['row_terminal_points']=np.asarray([points[int(s)]for s in d['seat']],np.float32);return d,td
def register():
 rows=[make_map(g,i)for g in (0,1)for i in range(4)]
 hold=read(PUBLIC_HOLD);assert len({q['map_sha']for q in rows})==8 and not(set(q['map_sha']for q in rows)&set(hold['geometry_digests']))
 keys=[key_for(row,kind,h)for row in rows for kind,h in [('self',None),('raw',0),('raw',1)]]
 assert len(keys)==24;dump(P/'maps.json',rows);dump(P/'map-registration.json',dict(source=source,maps_sha=H(P/'maps.json'),hold_public_sha=H(PUBLIC_HOLD),hold_geometry_digests=hold['geometry_digests'],keys=keys,plan='Each gen 4 new maps, 2 ordinary 18x12 DFS+45% loops and 2 near/mid own maps, one true current-model selfplay plus raw opponent each seat. All24 fixed natural keys; gen1 uses actual resulting gen0 checkpoint, not current parent masquerading. New map independence subject to independent D4 audit. No official/Baby/held geometry access.'))
 print('MAPS',H(P/'map-registration.json'),H(P/'maps.json'),flush=True)
def fixture():
 compiler();mreg=read(P/'map-registration.json');assert mreg['source']['commit']==source['commit'] and mreg['source']['tree']==source['tree'] and mreg['source']['script_sha']==H(P/'generate-map-v1.py') and mreg['maps_sha']==H(P/'maps.json')
 # Already opened own model fixture map, not any new training or sealed map. 
 row=read(W/'r160-course/maps.json')[0];row.update(generation=-1,map_sha=sha(cb(row['map'])),board_area=row['map']['cols']*row['map']['rows'],effective_area=AREA)
 e,producer=open_producer(P0,P0SHA,'raw',P0FP);cases=[]
 with tempfile.TemporaryDirectory() as tmp:
  d=pathlib.Path(tmp);ls=libs(d);orc=Oracle(tmp);rr,rproof=build_rand(d/'rand')
  for kind,hero,desired in itertools.product(('self','raw'),(0,),(True,False)):
   for prep in (True,False):
    # Prior seed fixture search only, cap stream never changed after selected fixture seed.
    tick=0 if prep else 60;j=tick//4;k=key_for(dict(row,index=0,generation=0),kind,None if kind=='self'else hero);k['generation']=-1;k['key']='fixture-'+kind+'-'+str(desired)+'-'+str(prep)
    while bool(draw(rr,k['cap_seed'])[j]<PROB)!=desired:k['cap_seed']+=1
    rng=stream(rr,k);a=arena(row)
    if not prep:
     for _ in range(15):a.advance([{},{}])
    b=a.clone();o=[pubsha(*b.observation(s))for s in (0,1)];r1=Response()if kind=='raw'else None;r2=Response()if kind=='raw'else None
    data,t=collect(a,row,k,producer,e,ls,rng,orc,r1,r2);t['public_sha']=o
    assert t['config']['cheap']==desired and a.tick==tick+4 and t['before_sha']==native(b)
    # cold-copy exact simulation and actor determinism through frozen public model.
    r3=Response()if kind=='raw'else None;r4=Response()if kind=='raw'else None
    data2,t2=collect(b,row,k,producer,e,ls,rng,orc,r3,r4);t2['public_sha']=o
    assert native(b)==native(a) and all(np.array_equal(data[z],data2[z])for z in data) and all(t[z]==t2[z]for z in t if z not in ('search_ms','response_ms'))
    p=P/'fixture'/(k['key']+'.npz');save(p,data);q=P/'fixture'/(k['key']+'.json');dump(q,t);cases.append(dict(key=k,row_sha=H(p),trace_sha=H(q),rows=len(data['seat']),visits=int(data['search_visits'].sum()),kind=kind,cheap=desired,prep=prep,coldcopy_exact=True,after_sha=native(a)))
 assert len(cases)==8
 # Two distinct cap schedules for fixture and byte hash, all 1800 draws are actual original Rand; not fake root statistics.
 dump(P/'fixture/report.json',dict(source=source,producer=producer,cap_wrapper_sha=sha(RAND_WRAPPER.encode()),cap_build=rproof,cases=cases,scope='8 actual one-decision original-C/PUCT prep and battle mixtures on already opened own fixture, independent cold copy same action and arrays; no complete natural game, no training labels.'))
 dump(P/'registration.json',dict(source=source,map_registration_sha=H(P/'map-registration.json'),maps_sha=H(P/'maps.json'),fixture_sha=H(P/'fixture/report.json'),keys=mreg['keys'],initial_parent=dict(path=str(P0.relative_to(W)),sha=P0SHA,kind='raw',fp=P0FP),schedule=dict(cheap_prob=PROB,cheap_visits=CHEAP,full_visits=FULL,cheap_weight=0,full_weight=1,area=AREA,depth=DEPTH,root_noise_on_full=True,root_temperature_full=[1.25,1.1,19],behavior_temperature=[.75,.15,19],coverage_full=EXPERIMENT,coverage_cheap=BASELINE,root_fpu_full=0.,root_fpu_cheap=.2,cpuct=1.1),scope='Full natural original-C game only, complete all12 keys per gen, genuine two-seat joint self or one real hero conditioned old37 raw dynamic. Cheap weight0/no root noise/temp1/root desired0/root FPU ordinary; original KataGo random draw compiled Rand (independent Tank cap stream, simultaneous shared cap), 2/12 scaled 100/600. Fixed depth1/no reuse/new graph per root/local 19x19 turn area/only WL no Go score; original behavior nonLCB and PVT LCB. No direct raw actions as labels. True complete full and cheap P/V/TD saved for separate exact original writer surprise. No Baby/official/new blind. Time >100 offline not strict deployment. Candidate generation only, no training.'))
 print('REG',H(P/'registration.json'),H(P/'fixture/report.json'),flush=True)
def root_files(folder,j):return folder/f'{j:04d}.npz',folder/f'{j:04d}.json'
def run(gen,part):
 reg=read(P/'registration.json');authpath=P/f'authorization-g{gen}.json';auth=read(authpath);assert reg['source']==source and reg['maps_sha']==H(P/'maps.json')and reg['fixture_sha']==H(P/'fixture/report.json')and auth['approved']and auth['registration_sha']==H(P/'registration.json')and auth['generation']==gen and auth['independent_sha']==H(W/auth['independent_path'])
 parent=auth['producer'];cp=W/parent['path'];e,producer=open_producer(cp,parent['sha'],parent['kind'],parent['fp']);assert producer==parent['identity']
 if gen==0:assert parent['sha']==P0SHA
 else:assert H(W/parent['generation0_manifest_path'])==parent['generation0_manifest_sha']and H(W/parent['training_receipt_path'])==parent['training_receipt_sha']and parent['sha']!=P0SHA
 maps={(q['generation'],q['index']):q for q in read(P/'maps.json')};compiler();out=P/f'g{gen}';out.mkdir(exist_ok=True)
 with tempfile.TemporaryDirectory() as tmp:
  d=pathlib.Path(tmp);ls=libs(d);orc=Oracle(tmp);tdlib=build_td(d/'td');rlib,rproof=build_rand(d/'rand')
  for key in reg['keys']:
   if key['generation']!=gen or key['ordinal']%4!=part:continue
   row=maps[gen,key['index']];folder=out/key['key'];folder.mkdir(exist_ok=True)
   if (folder/'receipt.json').exists():continue
   rng=stream(rlib,key);a=arena(row);assert native(a)==row['initial_state_sha'];rows=[];trs=[];rp=Response()if key['kind']=='raw'else None;ap=Response()if rp is not None else None
   for j in range(MAXROOTS):
    p,q=root_files(folder,j)
    if not q.exists():
     assert not p.exists();break
    t=read(q);assert H(p)==t['row_sha'] and native(a)==t['before_sha'] and t['config']==config(j,float(rng[0][j]))and t['public_sha']==[pubsha(*a.observation(s))for s in (0,1)]
    assert orc.step(a,t['actual_joint'])==t['events']and native(a)==t['after_sha']
    with np.load(p,allow_pickle=False)as z:rows.append({k:z[k].copy()for k in z.files})
    trs.append(t)
   while not a.terminal:
    j=len(rows);assert j<MAXROOTS and a.tick==j*4;public=[pubsha(*a.observation(s))for s in (0,1)]
    data,t=collect(a,row,key,producer,e,ls,rng,orc,rp,ap);t.update(public_sha=public,producer=producer);p,q=root_files(folder,j);save(p,data);t['row_sha']=H(p);dump(q,t);rows.append(data);trs.append(t)
    if (j+1)%32==0:dump(folder/'progress.json',dict(completed_roots=j+1,tick=a.tick,state_sha=native(a),terminal=a.terminal));print(key['key'],j+1,a.tick,flush=True)
   # Every natural complete root. Original C replay from tick0 and exact full public row values.
   b=arena(row);events=[]
   for j,(data,t)in enumerate(zip(rows,trs)):
    p,q=root_files(folder,j);assert H(p)==t['row_sha']and native(b)==t['before_sha']and t['public_sha']==[pubsha(*b.observation(s))for s in (0,1)]
    for k,s in enumerate(data['seat']):assert all(np.array_equal(data[name][k],x)for name,x in zip(('spatial','global_input','legal','cell','prep'),encode(b,int(s))))
    ev=orc.step(b,t['actual_joint']);assert ev==t['events']and native(b)==t['after_sha'];events+=ev
   assert b.terminal and native(b)==native(a);points=[float(a.scores()[0][s])for s in (0,1)]
   dd,td=td_encode(rows,points,tdlib);save(folder/'learner.npz',dd);np.save(folder/'td.npy',td)
   tape=folder/'tape.jsonl';tmp_tape=tape.with_suffix('.tmp')
   with tmp_tape.open('w')as f:
    for t in trs:f.write(json.dumps({k:t[k]for k in ('tick','before_sha','after_sha','public_sha','actual_joint','events','emitted','hp_before','hp_after','storm_before','storm_after','search_ms','response_ms')},separators=(',',':'),allow_nan=False)+'\n')
   os.replace(tmp_tape,tape)
   receipt=dict(key=key,game_key=key['key'],producer=producer,registration_sha=H(P/'registration.json'),authorization_sha=H(authpath),source=source,terminal=True,terminal_tick=a.tick,terminal_sha=native(a),terminal_points=points,points=points,tape_file=tape.name,tape_sha=H(tape),initial_sha=row['initial_state_sha'],board_area=row['board_area'],effective_area=AREA,roots=len(rows),rows=len(td),full_rows=int((~dd['cheap']).sum()),cheap_rows=int(dd['cheap'].sum()),visits=int(dd['search_visits'].sum()),root_visits=sum(t['config']['budget']for t in trs),learner_sha=H(folder/'learner.npz'),td_sha=H(folder/'td.npy'),root_files=[dict(npz=root_files(folder,j)[0].name,json=root_files(folder,j)[1].name,npz_sha=H(root_files(folder,j)[0]),json_sha=H(root_files(folder,j)[1]))for j in range(len(rows))],row_ids=dd['row_id'].tolist(),cap_stream_sha=sha(rng[0].tobytes()),behavior_stream_sha=[sha(x.tobytes())for x in rng[1:]],cap_build=rproof,events=events,shots=[sum(t['emitted'][s]for t in trs)for s in (0,1)],hits=[sum(z['owner']==s!=z['victim']for z in events)for s in (0,1)],selfhits=[sum(z['owner']==z['victim']==s for z in events)for s in (0,1)],search_over100=sum(t['search_ms']>100 for t in trs),response_over100=sum(t['response_ms']>100 for t in trs),strict_deployment_valid=False,learner_admission=False)
   dump(folder/'receipt.json',receipt);print('NATURAL',key['key'],len(rows),len(td),points,flush=True)
def manifest(gen):
 reg=read(P/'registration.json');ap=P/f'authorization-g{gen}.json';auth=read(ap);facts=[]
 for k in reg['keys']:
  if k['generation']!=gen:continue
  d=P/f'g{gen}'/k['key'];r=read(d/'receipt.json');assert r['key']==k and r['terminal']and r['registration_sha']==H(P/'registration.json')and r['authorization_sha']==H(ap)and r['producer']==auth['producer']['identity'] and H(d/'learner.npz')==r['learner_sha']and H(d/'td.npy')==r['td_sha'] and H(d/r['tape_file'])==r['tape_sha']
  facts.append(dict(key=k,game_key=k['key'],map_sha=k['map_sha'],seed=k['seed'],role=k['kind'],hero_seat=k['hero'],path=str(d.relative_to(W)),receipt_sha=H(d/'receipt.json'),learner_sha=r['learner_sha'],td_sha=r['td_sha'],rows=r['rows'],roots=r['roots'],terminal_points=r['terminal_points'],terminal_sha=r['terminal_sha'],tape_file=r['tape_file'],tape_sha=r['tape_sha'],board_area=r['board_area'],effective_area=r['effective_area'],root_files=r['root_files']))
 assert len(facts)==12
 dump(P/f'g{gen}'/'generation-manifest.json',dict(schema='r197-generation-manifest-v1',generation=gen,registration_sha=H(P/'registration.json'),authorization_sha=H(ap),source=source,producer=auth['producer']['identity'],producer_checkpoint_sha=auth['producer']['sha'],producer_fp=auth['producer']['fp'],games=facts,rows=sum(q['rows']for q in facts),roots=sum(q['roots']for q in facts),all_natural=True,training_admission=False))
 print('MANIFEST',H(P/f'g{gen}'/'generation-manifest.json'),flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='register-maps':register()
 elif mode=='fixture':fixture()
 elif mode=='run':run(int(sys.argv[2]),int(sys.argv[3]))
 elif mode=='manifest':manifest(int(sys.argv[2]))
