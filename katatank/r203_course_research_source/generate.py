"""R203 private authored COURSE generation: full natural 2P, true variable-cap search, no raw opponent labels."""
import pathlib,json,os,sys,math,time,hashlib,subprocess,ctypes,tempfile,collections,itertools,gzip,zipfile
import numpy as np,torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
os.environ.update(KATATANK_ACTION_PROFILE='grid97-v1',KATATANK_FIRE_PROFILE='locked-flight-2p-v3',KATATANK_FEATURE_PROFILE='subcell-v2')
P=pathlib.Path(__file__).resolve().parent;W=P.parent;SRC=W/'R160-code';sys.path[:0]=[str(SRC),str(SRC/'python')]
from katatank.native_arena import NativeArena
from katatank.referee_build import ARCHIVE,ARCHIVE_SHA,SOURCE_SHA,load
from katatank.duel_r150_response_search import Search as RawSearch,Response,response_sources,pubsha,native,strict
from katatank.duel_frontload_course import rival as old_rival
from katatank.duel_beam_course import rank
from katatank.duel_r73_conditioned_search import nearest
from katatank.native_arena import action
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
def raw_record(p):
 p=pathlib.Path(p);blob=p.read_bytes()
 if p.suffix!='.gz':return blob
 side=pathlib.Path(str(p)+'.sha256.json');proof=json.loads(side.read_bytes());raw=gzip.decompress(blob)
 assert proof==dict(codec='gzip',raw_sha=sha(raw),compressed_sha=sha(blob),raw_bytes=len(raw),compressed_bytes=len(blob))
 return raw
def read(p):return json.loads(raw_record(p))
def transport_proof(p):
 p=pathlib.Path(p);raw=raw_record(p);proof=json.loads(pathlib.Path(str(p)+'.sha256.json').read_bytes());assert sha(raw)==proof['raw_sha'];return proof

def dump(p,q):
 p=pathlib.Path(p);t=p.with_suffix(p.suffix+'.tmp');raw=json.dumps(q,indent=2,allow_nan=False).encode('utf-8')
 if p.suffix=='.gz':
  blob=gzip.compress(raw,compresslevel=6,mtime=0);assert gzip.decompress(blob)==raw
  t.write_bytes(blob);os.replace(t,p)
  side=pathlib.Path(str(p)+'.sha256.json');st=side.with_suffix('.tmp');st.write_text(json.dumps(dict(codec='gzip',raw_sha=sha(raw),compressed_sha=sha(blob),raw_bytes=len(raw),compressed_bytes=len(blob)),indent=2));os.replace(st,side)
  assert raw_record(p)==raw
 else:t.write_bytes(raw);os.replace(t,p)
def save(p,d):
 p=pathlib.Path(p);t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**d);os.replace(t,p)
def git(x):return subprocess.check_output(['git','-C',str(SRC),'rev-parse',x],text=True).strip()
assert git('HEAD')=='c3e343fcc13ecf7ef29aaa11aa3cc06452e04866' and not subprocess.check_output(['git','-C',str(SRC),'diff','HEAD','--'],text=True)
priorlib=W/'r182c-cache/locked-root-prior.so';LOCK='efcf293da195d08b710009e30637fd2a6ef67fa4e0b707433d6e0a45647f9972';assert H(priorlib)==LOCK
PUBLIC_HOLD=W/'R197-final-holdout-control/public-commitment.json'
assert H(PUBLIC_HOLD)=='85ad4291f926f2e365017a6ad8b8fd600a2cc6c7be551823275a2c3bd2bbfe73'
P0=W/'r148-grid97/trained.ckpt';P0SHA='361c6cda54771e233cdcb86387347b5e7030ba5e24440d7429f2d90844968fee';P0FP='c212175219b3769b181ccf1b26562aaec9b3a4e496ea9c1b39451d74e8699ed9'
assert H(P0)==P0SHA
P1=W/'r197-g0-learner/candidate.ckpt';P1SHA='c8faa1a9d7c359a38c6e40147189da1d9e17d375df38a3dda82007f723b9a883';P1FP='ed65b77aded024f3043561c94adde9e8d24b18a0845c826494b17cb74130a904';assert H(P1)==P1SHA
rand_sources=['rand.cpp','rand_helpers.cpp','global.cpp','hash.cpp','sha2.cpp','md5.cpp','timer.cpp','datetime.cpp']
source=dict(commit=git('HEAD'),tree=git('HEAD^{tree}'),script_sha=H(pathlib.Path(__file__)),response_sources=response_sources(),guide_sources={k:H(SRC/'katatank'/k)for k in ['duel_r79_course.py','duel_r74_reach_compare.py','duel_beam_course.py','duel_frontload_course.py','duel_r73_conditioned_search.py','root_prior_search.py']},prior_library_sha=LOCK,referee_archive=ARCHIVE_SHA,referee_c=SOURCE_SHA['referee.c'],rand_sources={k:H(SRC/'cpp/core'/k)for k in rand_sources+['rand.h']},original_play_sha=H(SRC/'cpp/program/play.cpp'),original_cfg_sha=H(SRC/'cpp/configs/training/selfplay1.cfg'))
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
STRATA=((96,False),(96,True),(144,False),(144,True),(210,False),(210,True))
def make_map(i):
 distance,cover=STRATA[i];seed=2030201+7919*i
 # Sizes/cell parameters predeclared as distinct physical geometries; no outcome access.
 cols,rows,cs=((8,5,72),(8,6,73),(9,5,74),(9,6,75),(10,5,76),(10,6,77))[i]
 extra=[] if not cover else [(cs,2*cs,2*cs,2*cs),((cols-2)*cs,(rows-2)*cs,(cols-2)*cs,(rows-1)*cs)]
 mp,g=rectangle(cols,rows,cs,set(),extra);mp['mapVersion']='r203-course-v1'
 theta=(-.33,.24,.41,-.48,.2,-.29)[i];cx,cy=mp['width']/2,mp['height']/2
 dx,dy=distance/2*math.cos(theta),distance/2*math.sin(theta)
 sp=[dict(x=cx-dx,y=cy-dy,angle=theta+.75+.06*i),dict(x=cx+dx,y=cy+dy,angle=theta+math.pi-.86+.05*i)]
 assert min(g.clearance((x['x'],x['y']),(x['x'],x['y']))for x in sp)>16.05
 row=dict(generation=0,index=i,map=mp,map_sha=sha(cb(mp)),spawns=sp,types=['scout','scout'],seed=seed,tier='authored-course',board_area=cols*rows,effective_area=AREA,distance=distance,cover=cover)
 a=arena(row);row.update(initial_state_sha=native(a),graph_nodes=len(g.p),graph_edges=len(g.edge_records))
 return row
def key_for(row,opponent,hero,mode):
 i=row['index'];oi=('old','strong').index(opponent);mi=('control','guide').index(mode);pair=i*4+hero*2+oi;ordinal=2*pair+mi;base=203100000+pair*10000
 return dict(generation=0,index=i,ordinal=ordinal,key=f'g0-{i}-{hero}-{opponent}-{mode}',kind='raw',opponent=opponent,mode=mode,hero=hero,map_sha=row['map_sha'],seed=row['seed'],cap_seed=base+1,behavior_seeds=[base+2,base+3],prior_seed_base=base+100)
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
 return sha(cb(dict(scope='R203-course-row-v1',generation=key['generation'],game=key['key'],map=key['map_sha'],seed=key['seed'],seat=seat,tick=tick,producer=producer,root=root)))
def hp(a):return [float(x.hp)for x in a.match.S.tanks[:2]]
class CourseResponse(Response):
 def __init__(self,opponent):
  super().__init__()
  if opponent not in ('old','strong'):raise ValueError('opponent')
  self.opponent=opponent
  if opponent=='old':self.source_sha=H(SRC/'katatank'/'duel_frontload_course.py')
 def __call__(self,o,c):
  if self.opponent=='strong':return super().__call__(o,c)
  k=pubsha(o,c)
  if k not in self.cache:
   raw=old_rival(o,c);norm=strict(raw,o)
   self.cache[k]=dict(public_sha=k,response_source=self.source_sha,response_id='r79-original-course-pursuit-v1',raw=raw,normalized=norm,reason='original_r79_public',used_raw=True)
  return self.cache[k]
def mix_prior(p,mask,j,mode):
 if mode not in ('guide','control') or not isinstance(j,int) or not 0<=j<len(mask) or not mask[j] or not np.isfinite(p).all() or np.any(p[~mask]!=0) or np.any(p<0) or abs(p.sum()-1)>2e-6:raise ValueError('invalid guide prior')
 q=p.copy()
 if mode=='guide':
  q*=.8;q[j]+=.2;q/=q.sum()
 assert not np.any(q[~mask]!=0)
 return q
class GuideSearch(RawSearch):
 def __init__(self,*args,hint,mode,**kw):
  super().__init__(*args,**kw);self.hint=hint;self.mode=mode;self.context+=b'\0R203:'+mode.encode()
 def _init(self,arena,depth,evaluation=None):
  node,new=super()._init(arena,depth,evaluation)
  if depth==0 and new and self.hint is not None:
   h=self.hero;m=encode(arena,h)[2];p=node.priors[h].copy();q=mix_prior(p,m,self.hint,self.mode);node.priors[h]=q
   self.root_prior_trace['guide']=dict(hint=self.hint,seat=h,mode=self.mode,pre=p.tolist(),applied=q.tolist(),mix=.2 if self.mode=='guide' else 0.)
  return node,new

WIDTH=2;HORIZON=12;CAP=690
def beamroll(root,seat,orc,response,*,reuse_rank=False):
    if type(reuse_rank)!=bool:raise ValueError("explicit rank reuse mode")
    hp=[root.match.S.tanks[s].hp for s in (seat,1-seat)]
    start=time.monotonic();edges=[];layers=[];front=[(root.clone(),[],[],False,0,0,None)]
    leaves=[];nodes=0;pruned=0;stalled=False
    def key(x):
        ar,seq,trace,win,hit,shot,hurt=x
        # Each candidate owns an exact native clone created immediately
        # before item['rank']; retained candidates are never advanced in place.
        # Expansions clone them again. Fixed seat and initial HP for this call;
        # rank reads only public observation or terminal read-only score.
        # Thus its recorded float is the same pure value; no cross-state key,
        # hidden physics information, changed tie ordering or new policy input.
        score=trace[-1]['rank'] if reuse_rank and trace else rank(ar,seat,hp)
        return (hurt is None,hit,shot,win,score,tuple(-j for j in seq))
    for dep in range(HORIZON):
        nxt=[];layer=[]
        for ar,seq,trace,win,hit,shot,hurt in front:
            if nodes>=CAP:stalled=True;break
            mask=encode(ar,seat)[2];ids=np.flatnonzero(mask).tolist();fireids=np.flatnonzero(mask&FIRE).tolist()
            raw=response(*ar.observation(1-seat))['raw'];cmd=action(raw);err,oi=nearest(cmd);opmask=encode(ar,1-seat)[2]
            layer.append(dict(parent_sha=native(ar),seq=seq,legal_ids=ids,fire_ids=fireids,opponent=raw))
            for j in ids:
                if nodes>=CAP:stalled=True;break
                t=time.perf_counter_ns();z=ar.clone();acts=[None,None];acts[seat]=dict(ACTIONS[j]);acts[1-seat]=raw
                oldhp=z.match.S.tanks[seat].hp;storm=z.match.S.stormHits[seat];req=bool(FIRE[j]);n=0;clock=[]
                if req:cl=z.clone();clock,n=physics(cl,acts,seat)
                ev=orc.step(z,acts)
                if req:assert cl.native_state_bytes()==z.native_state_bytes()
                injured=any(x['victim']==seat for x in ev) or z.match.S.tanks[seat].hp<oldhp or z.match.S.stormHits[seat]>storm
                ownhit=sum(x['owner']==seat and x['victim']!=seat for x in ev)
                item=dict(tick=ar.tick,parent_seq=seq,parent_sha=native(ar),actual_joint=acts,chosen=j,legal_fire_ids=fireids,legal_ids=ids,request=req,emitted=n,clock=clock,events=ev,step_ms=(time.perf_counter_ns()-t)/1e6,enemy_continuous=cmd,enemy_nearest=oi,enemy_quantization_error=err,enemy_nearest_v3_legal=bool(opmask[oi]),after_state_sha=native(z),injured=injured,rank=float(rank(z,seat,hp)),terminal=z.terminal)
                nodes+=1;edges.append(item);child=(z,seq+[j],trace+[item],win or bool(fireids),hit+ownhit,shot+n,ar.tick if injured else None)
                if injured or z.terminal:leaves.append(child)
                else:nxt.append(child)
        nxt.sort(key=key,reverse=True);pruned+=max(0,len(nxt)-WIDTH);front=nxt[:WIDTH]
        layers.append(dict(depth=dep+1,parents=layer,retained=[x[1] for x in front],pruned=max(0,len(nxt)-WIDTH)))
        if not front or stalled:break
    choices=front+leaves;assert choices
    a,seq,traces,_,_,_,hurt=max(choices,key=lambda x:(x[4]>0 and x[6] is None,x[3],x[6] is None,x[4],x[5],len(x[1]),key(x)))
    first_window=next((x['tick'] for x in traces if x['legal_fire_ids']),None)
    check=root.clone()
    for x in traces:
        assert native(check)==x['parent_sha'] and np.flatnonzero(encode(check,seat)[2]).tolist()==x['legal_ids']
        assert response(*check.observation(1-seat))['raw']==x['actual_joint'][1-seat]
        assert orc.step(check,x['actual_joint'])==x['events'] and native(check)==x['after_state_sha']
    assert native(check)==native(a)
    reason='terminal' if a.terminal else 'first-own-injury' if hurt is not None else 'node-cap' if stalled else 'horizon'
    stats=dict(arm='beam',roots=len(traces),budget=CAP,depth=HORIZON,depth_actual=len(layers),nodes=nodes,pruned=pruned,cap_hit=stalled,exhaustive=not(pruned or stalled),first_window=first_window,first_own_damage=hurt,preown_window=first_window is not None and (hurt is None or first_window<=hurt),end_tick=a.tick,stop_reason=reason,terminal=a.terminal,end_sha=native(a),points=None,requests=sum(x['request'] for x in traces),emitted=sum(x['emitted'] for x in traces),hits=sum(v['owner']==seat and v['victim']!=seat for x in traces for v in x['events']),self_hits=sum(v['owner']==seat and v['victim']==seat for x in traces for v in x['events']),over100=None,median_ms=None,root_response_legal=traces[0]['enemy_nearest_v3_legal'],root_response_covered=None,root_exact_response_match=True,actual_enemy_outside_v3=sum(not x['enemy_nearest_v3_legal'] for x in traces),actual_opponent_actions=len(traces),root_quantization_error=traces[0]['enemy_quantization_error'],seconds=time.monotonic()-start)
    if a.terminal:pts,_=a.scores();stats['points']=[pts[i] for i in (0,1)]
    return stats,traces,dict(layers=layers,edges=edges),None

def collect(a,row,key,producer,e,ls,rng,orc,rp,ap):
 tick=a.tick;j=tick//4;root=native(a);cfg=config(j,float(rng[0][j]));seeds=[key['prior_seed_base']+2*j+s for s in (0,1)];seats=(0,1)if key['kind']=='self'else(key['hero'],);st=time.perf_counter_ns()
 if rp is not None:rp.cache.clear();ap.cache.clear()
 hint=None;guide=None;guide_ms=0.
 if tick>=60 and not cfg['cheap']:
  t0=time.perf_counter_ns();gstat,gtrace,gtree,_=beamroll(a,key['hero'],orc,CourseResponse(key['opponent']),reuse_rank=True);hint=int(gtrace[0]['chosen']);assert encode(a,key['hero'])[2][hint];guide=dict(hint=hint,stats=gstat,selected=gtrace,tree=gtree);guide_ms=(time.perf_counter_ns()-t0)/1e6
 with fast_public_observation(True),root_encode_cache(True),GraphTable(ls[0])as tab,RootPriorContext(str(priorlib),seeds,RootPriorConfig(cfg['root_temperature'],cfg['noise'],10.83,.25))as ctx:
  cls=GuideSearch;kw=dict(hero=key['hero'],response=rp,hint=hint,mode=key['mode'])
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
 tr=dict(guide=guide,guide_ms=guide_ms,tick=tick,before_sha=root,after_sha=native(a),public_sha=None,cap_draw=float(rng[0][j]),config=cfg,prior_seeds=seeds,root_prior=trace,joint=joint,children=children,offers=offers,edges=edges,lcb=diag,behavior=behavior,chosen_ids=ids,actual_joint=actions,actual_joint_visited=match is not None,actual_response=offer,events=events,emitted=em,hp_before=pre,hp_after=hp(a),storm_before=storm0,storm_after=list(a.match.S.stormHits[:2]),frames=frames,search_ms=ms,response_ms=res_ms,real_seats=list(seats))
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
 rows=[make_map(i)for i in range(6)];hold=read(PUBLIC_HOLD);assert len({q['map_sha']for q in rows})==6 and not(set(q['map_sha']for q in rows)&set(hold['geometry_digests']))
 keys=[key_for(row,opponent,h,mode)for row in rows for h in (0,1)for opponent in ('old','strong')for mode in ('control','guide')]
 assert len(keys)==48;dump(P/'maps.json',rows)
 gate=dict(net_extra_clean_active=4,layouts=3,strong_extra_clean_active=1,positive_clean_fire_rows=32,positive_games=4,strict_preinjury_hits=8,own_reflection_injury=0,selected_unique_clean_fire_rows=16,selected_games=4,selected_strong_rows=4,selected_true_hit_roots=4)
 dump(P/'gate.json',gate)
 dump(P/'map-registration.json',dict(source=source,maps_sha=H(P/'maps.json'),hold_public_sha=H(PUBLIC_HOLD),hold_geometry_digests=hold['geometry_digests'],keys=keys,gate_sha=H(P/'gate.json'),plan='Six authored maps; all 48 exact keys, paired common seeds; full original natural games only, pending independent geometry and source approval.'))
 print('MAPS',H(P/'map-registration.json'),H(P/'maps.json'),flush=True)
def fixture():
 compiler();mreg=read(P/'map-registration.json');assert mreg['source']==source and mreg['maps_sha']==H(P/'maps.json')
 e,producer=open_producer(P1,P1SHA,'swa',P1FP);cases=[]
 # A known course root already opened in R160, not a registered new map.
 row=read(W/'r160-course/maps.json')[0];row.update(index=0,generation=-1,map_sha=sha(cb(row['map'])),board_area=row['map']['cols']*row['map']['rows'],effective_area=AREA)
 (P/'fixture').mkdir(exist_ok=True)
 with tempfile.TemporaryDirectory() as tmp:
  d=pathlib.Path(tmp);ls=libs(d);orc=Oracle(tmp);rr,rproof=build_rand(d/'rand')
  for opponent,hero,cheap,prep in itertools.product(('old','strong'),(0,1),(True,False),(True,False)):
   tick=0 if prep else 60;j=tick//4;k=key_for(row,opponent,hero,'control');k['generation']=-1
   while bool(draw(rr,k['cap_seed'])[j]<PROB)!=cheap:k['cap_seed']+=1
   rng=stream(rr,k);root=arena(row)
   if not prep:
    for _ in range(15):root.advance([{},{}])
   pair=[]
   for mode in ('control','guide'):
    k=dict(k,mode=mode,key=f'fixture-{opponent}-{hero}-{cheap}-{prep}-{mode}')
    a=root.clone();public=[pubsha(*a.observation(s))for s in (0,1)]
    data,t=collect(a,row,k,producer,e,ls,rng,orc,CourseResponse(opponent),CourseResponse(opponent));t['public_sha']=public
    assert t['config']['cheap']==cheap and a.tick==tick+4 and t['before_sha']==native(root)
    cold=root.clone();assert orc.step(cold,t['actual_joint'])==t['events'] and native(cold)==native(a)
    assert data['search_visits'].sum()==(2 if cheap else 12) and data['legal'][0,int(data['chosen'][0])]
    if not prep and not cheap:
     gp=t['root_prior']['guide'];pre=np.array(gp['pre']);post=np.array(gp['applied']);assert np.array_equal(post,data['target_priors'][0]);assert np.count_nonzero(data['search_visits'][0])>=2
     assert np.array_equal(post,mix_prior(pre,data['legal'][0],gp['hint'],mode))
    else:
     assert t['guide'] is None and 'guide' not in t['root_prior']
    pp=P/'fixture'/(k['key']+'.npz');save(pp,data);q=P/'fixture'/(k['key']+'.json.gz');dump(q,t);cases.append(dict(key=k,row_sha=H(pp),trace_sha=H(q),trace_transport=transport_proof(q),visits=int(data['search_visits'].sum()),multi=int(np.count_nonzero(data['search_visits'][0])),guide_ms=t['guide_ms'],search_ms=t['search_ms'],cold_replay_exact=True,after_sha=native(a)));pair.append((data,t))
   if prep or cheap:
    assert all(np.array_equal(pair[0][0][z],pair[1][0][z])for z in pair[0][0]if z!='row_id') and pair[0][1]['after_sha']==pair[1][1]['after_sha']
   else:
    assert pair[0][1]['guide']['hint']==pair[1][1]['guide']['hint'] and pair[0][1]['guide']['stats']['nodes']==pair[1][1]['guide']['stats']['nodes']
   print('FIXTURE',opponent,hero,cheap,prep,[(x[1]['guide_ms'],x[1]['search_ms'])for x in pair],flush=True)
 # Synthetic negative mixing cases before any full game.
 p0=np.array([.5,.5,0.]);mask=np.array([True,True,False]);neg=[]
 for name,p,m,h,mode in [('illegal',p0,mask,2,'guide'),('negative',np.array([-1.,2.,0.]),mask,0,'guide'),('leak',np.array([.4,.5,.1]),mask,0,'guide'),('badmode',p0,mask,0,'x'),('badnorm',p0*.5,mask,0,'control')]:
  try:mix_prior(p,m,h,mode)
  except ValueError:neg.append(name)
  else:raise AssertionError(name)
 dump(P/'fixture/report.json',dict(source=source,producer=producer,cases=cases,negatives=neg,cap_build=rproof,scope='32 actual one-root prep/battle cases on opened historical own map, actual C cold replay; no full natural, no new training labels.'))
 dump(P/'registration.json',dict(source=source,map_registration_sha=H(P/'map-registration.json'),maps_sha=H(P/'maps.json'),gate_sha=H(P/'gate.json'),fixture_sha=H(P/'fixture/report.json'),keys=mreg['keys'],stages=[dict(index=i,keys=[q['key']for q in mreg['keys']if q['index']==i],parts=[[q['key']for q in mreg['keys']if q['index']==i and q['ordinal']%4==j]for j in range(4)])for i in range(6)],transport=dict(codec='gzip',canonical_raw='json.dumps indent2 UTF8',sidecar='raw_sha/compressed_sha/raw_bytes/compressed_bytes',roundtrip=True),initial_parent=dict(path=str(P1.relative_to(W)),sha=P1SHA,kind='swa',fp=P1FP),schedule=dict(cheap_prob=.75,cheap_visits=2,full_visits=12,depth=1,guide_mix=.2,guide_only='full battle',guide_width=2,guide_depth=12,guide_cap=690,cheap_weight=0,full_weight=1,area=361),scope='All 48 natural, no run before separate independent source fixture geometry approval and fixed SHA authorization. Offline teacher; no Baby/official/held geometry.'))
 print('REG',H(P/'registration.json'),H(P/'fixture/report.json'),flush=True)
def root_files(folder,j):return folder/f'{j:04d}.npz',folder/f'{j:04d}.json.gz'
def stage_roster(reg,stage):
 if type(stage)!=int or not 0<=stage<6:raise ValueError('invalid stage')
 keys=[q for q in reg['keys']if q['index']==stage]
 assert len(keys)==8 and len({q['key']for q in keys})==8
 expected=dict(index=stage,keys=[q['key']for q in keys],parts=[[q['key']for q in keys if q['ordinal']%4==j]for j in range(4)])
 assert reg['stages'][stage]==expected and all(len(z)==2 for z in expected['parts'])
 return expected
def stage_gate(reg,stage,part,approval,previous,reg_sha,auth_sha,previous_sha=None):
 roster=stage_roster(reg,stage)
 if type(part)!=int or not 0<=part<4:raise ValueError('invalid worker')
 assert approval['approved'] is True and approval['stage']==stage and approval['registration_sha']==reg_sha and approval['authorization_sha']==auth_sha and approval['roster']==roster
 if stage==0:assert previous is None and previous_sha is None and approval['previous_archive_receipt_sha'] is None
 else:
  assert isinstance(previous,dict) and previous_sha==approval['previous_archive_receipt_sha'] and previous['stage']==stage-1 and previous['registration_sha']==reg_sha and previous['authorization_sha']==auth_sha and previous['roster']==stage_roster(reg,stage-1)
  assert previous['complete'] is True and previous['library_verified'] is True and isinstance(previous['library_id'],str) and previous['library_id'].startswith('libfile_') and previous['zip_sha']==previous['library_download_sha'] and previous['manifest_sha']==approval['previous_manifest_sha']
 return roster['parts'][part]
def verify_zip(p,m):
 with zipfile.ZipFile(p)as z:
  expected={q['path']:q['sha']for q in m['files']};mn='batch-manifest.json'
  assert len(z.namelist())==len(expected)+1 and set(z.namelist())==set(expected)|{mn}
  assert z.testzip() is None and json.loads(z.read(mn))==m
  for n,h in expected.items():assert sha(z.read(n))==h
 return H(p)
def previous_archive(reg,stage,approval):
 ap=P/'archives'/f'stage-{stage}-verified.json';receipt=read(ap);assert H(ap)==approval['previous_archive_receipt_sha']
 mp=P/'archives'/f'stage-{stage}-manifest.json';zp=P/'archives'/f'stage-{stage}.zip';m=read(mp)
 assert H(mp)==receipt['manifest_sha'] and m['complete']is True and m['stage']==stage and m['roster']==stage_roster(reg,stage) and m['registration_sha']==H(P/'registration.json') and m['authorization_sha']==H(P/'authorization-g0.json') and len(m['games'])==8
 assert verify_zip(zp,m)==receipt['zip_sha']==receipt['library_download_sha']
 return receipt,H(ap)
def stage_fixture():
 # Gate tests only, synthetic prior receipts, no actual game/Library claims.
 reg=read(P/'registration.json');rs=H(P/'registration.json');aus='a'*64
 zero=dict(approved=True,stage=0,registration_sha=rs,authorization_sha=aus,roster=stage_roster(reg,0),previous_archive_receipt_sha=None)
 one=dict(approved=True,stage=1,registration_sha=rs,authorization_sha=aus,roster=stage_roster(reg,1),previous_archive_receipt_sha='b'*64,previous_manifest_sha='c'*64)
 prev=dict(stage=0,registration_sha=rs,authorization_sha=aus,roster=stage_roster(reg,0),complete=True,library_verified=True,library_id='libfile_fixture_not_real',zip_sha='d'*64,library_download_sha='d'*64,manifest_sha='c'*64)
 assert len(stage_gate(reg,0,0,zero,None,rs,aus))==2
 assert len(stage_gate(reg,1,3,one,prev,rs,aus,'b'*64))==2
 rejects=[]
 for name,st,pa,ap,pr,ps in [('cross_stage',2,0,one,prev,'b'*64),('wrong_previous_hash',1,0,one,prev,'a'*64),('partial',1,0,one,dict(prev,complete=False),'b'*64),('reuse',1,0,one,dict(prev,stage=1),'b'*64),('unverified_library',1,0,one,dict(prev,library_verified=False),'b'*64),('different_download',1,0,one,dict(prev,library_download_sha='f'*64),'b'*64),('wrong_roster',1,0,dict(one,roster=stage_roster(reg,0)),prev,'b'*64),('wrong_auth',1,0,dict(one,authorization_sha='f'*64),prev,'b'*64),('wrong_manifest',1,0,one,dict(prev,manifest_sha='f'*64),'b'*64),('bad_part',1,4,one,prev,'b'*64),('zero_replay',0,0,zero,prev,'b'*64)]:
  try:stage_gate(reg,st,pa,ap,pr,rs,aus,ps)
  except (AssertionError,ValueError):rejects.append(name)
  else:raise AssertionError(name)
 dump(P/'stage-fixture.json',dict(registration_sha=rs,positive=2,negatives=rejects,scope='synthetic gate fixtures only; no true stage, Library upload or natural game.'))
 print('STAGE-FIXTURE',H(P/'stage-fixture.json'),flush=True)
def run(gen,part,stage):
 reg=read(P/'registration.json');authpath=P/f'authorization-g{gen}.json';auth=read(authpath);assert reg['source']==source and reg['maps_sha']==H(P/'maps.json')and reg['fixture_sha']==H(P/'fixture/report.json')and auth['approved']and auth['registration_sha']==H(P/'registration.json')and auth['generation']==gen and auth['independent_sha']==H(W/auth['independent_path'])
 assert not (P/'archives'/f'stage-{stage}-verified.json').exists(),'stage already archived; cannot replay'
 approval=read(P/f'approval-stage-{stage}.json');previous,previous_sha=(None,None)if stage==0 else previous_archive(reg,stage-1,approval)
 allowed=stage_gate(reg,stage,part,approval,previous,H(P/'registration.json'),H(authpath),previous_sha)
 parent=auth['producer'];cp=W/parent['path'];e,producer=open_producer(cp,parent['sha'],parent['kind'],parent['fp']);assert producer==parent['identity']
 assert gen==0 and parent['sha']==P1SHA and parent['fp']==P1FP and auth['scope']=='R203-all48' and auth['gate_sha']==reg['gate_sha'] and H(P/'gate.json')==reg['gate_sha']
 maps={(q['generation'],q['index']):q for q in read(P/'maps.json')};compiler();out=P/f'g{gen}';out.mkdir(exist_ok=True)
 with tempfile.TemporaryDirectory() as tmp:
  d=pathlib.Path(tmp);ls=libs(d);orc=Oracle(tmp);tdlib=build_td(d/'td');rlib,rproof=build_rand(d/'rand')
  for key in reg['keys']:
   if key['generation']!=gen or key['key']not in allowed:continue
   row=maps[gen,key['index']];folder=out/key['key'];folder.mkdir(exist_ok=True)
   if (folder/'receipt.json').exists():continue
   rng=stream(rlib,key);a=arena(row);assert native(a)==row['initial_state_sha'];rows=[];trs=[];rp=CourseResponse(key['opponent']);ap=CourseResponse(key['opponent'])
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
   receipt=dict(key=key,game_key=key['key'],producer=producer,registration_sha=H(P/'registration.json'),authorization_sha=H(authpath),source=source,terminal=True,terminal_tick=a.tick,terminal_sha=native(a),terminal_points=points,points=points,tape_file=tape.name,tape_sha=H(tape),initial_sha=row['initial_state_sha'],board_area=row['board_area'],effective_area=AREA,roots=len(rows),rows=len(td),full_rows=int((~dd['cheap']).sum()),cheap_rows=int(dd['cheap'].sum()),visits=int(dd['search_visits'].sum()),root_visits=sum(t['config']['budget']for t in trs),learner_sha=H(folder/'learner.npz'),td_sha=H(folder/'td.npy'),root_files=[dict(npz=root_files(folder,j)[0].name,json=root_files(folder,j)[1].name,npz_sha=H(root_files(folder,j)[0]),json_sha=H(root_files(folder,j)[1]),trace_transport=transport_proof(root_files(folder,j)[1]))for j in range(len(rows))],row_ids=dd['row_id'].tolist(),cap_stream_sha=sha(rng[0].tobytes()),behavior_stream_sha=[sha(x.tobytes())for x in rng[1:]],cap_build=rproof,events=events,shots=[sum(t['emitted'][s]for t in trs)for s in (0,1)],hits=[sum(z['owner']==s!=z['victim']for z in events)for s in (0,1)],selfhits=[sum(z['owner']==z['victim']==s for z in events)for s in (0,1)],search_over100=sum(t['search_ms']>100 for t in trs),response_over100=sum(t['response_ms']>100 for t in trs),strict_deployment_valid=False,learner_admission=False)
   dump(folder/'receipt.json',receipt);print('NATURAL',key['key'],len(rows),len(td),points,flush=True)
def archive_stage(stage):
 reg=read(P/'registration.json');authpath=P/'authorization-g0.json';auth=read(authpath);roster=stage_roster(reg,stage)
 assert reg['source']==source and auth['approved']and auth['registration_sha']==H(P/'registration.json')
 approval=read(P/f'approval-stage-{stage}.json');prev,ps=(None,None)if stage==0 else previous_archive(reg,stage-1,approval)
 stage_gate(reg,stage,0,approval,prev,H(P/'registration.json'),H(authpath),ps)
 out=P/'archives';out.mkdir(exist_ok=True);zp=out/f'stage-{stage}.zip';mp=out/f'stage-{stage}-manifest.json'
 assert not zp.exists()and not mp.exists()
 games=[];files=[]
 for k in roster['keys']:
  folder=P/'g0'/k;r=read(folder/'receipt.json')
  assert r['terminal']and r['game_key']==k and r['registration_sha']==H(P/'registration.json')and r['authorization_sha']==H(authpath)and r['producer']==auth['producer']['identity']
  for rec in r['root_files']:
   p0=folder/rec['npz'];q=folder/rec['json'];assert H(p0)==rec['npz_sha']and H(q)==rec['json_sha']and transport_proof(q)==rec['trace_transport']
  assert len(r['root_files'])==r['roots']and H(folder/'learner.npz')==r['learner_sha']and H(folder/'td.npy')==r['td_sha']and H(folder/r['tape_file'])==r['tape_sha']
  games.append(dict(key=k,receipt_sha=H(folder/'receipt.json'),terminal_tick=r['terminal_tick'],roots=r['roots'],points=r['points']))
  for f in sorted(folder.iterdir()):
   assert f.is_file() and '.tmp'not in f.name
   files.append(dict(path=str(f.relative_to(P)),sha=H(f),bytes=f.stat().st_size))
 assert len(games)==8
 m=dict(complete=True,stage=stage,roster=roster,registration_sha=H(P/'registration.json'),authorization_sha=H(authpath),games=games,files=files)
 dump(mp,m);t=zp.with_suffix('.tmp')
 with zipfile.ZipFile(t,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
  z.write(mp,'batch-manifest.json')
  for f in files:z.write(P/f['path'],f['path'])
 assert verify_zip(t,m)==H(t);os.replace(t,zp)
 print('ARCHIVE',stage,H(mp),H(zp),zp.stat().st_size,flush=True)
def manifest(gen):
 reg=read(P/'registration.json');ap=P/f'authorization-g{gen}.json';auth=read(ap);facts=[]
 for k in reg['keys']:
  if k['generation']!=gen:continue
  d=P/f'g{gen}'/k['key'];r=read(d/'receipt.json');assert r['key']==k and r['terminal']and r['registration_sha']==H(P/'registration.json')and r['authorization_sha']==H(ap)and r['producer']==auth['producer']['identity'] and H(d/'learner.npz')==r['learner_sha']and H(d/'td.npy')==r['td_sha'] and H(d/r['tape_file'])==r['tape_sha']
  facts.append(dict(key=k,game_key=k['key'],map_sha=k['map_sha'],seed=k['seed'],role=k['kind'],hero_seat=k['hero'],path=str(d.relative_to(W)),receipt_sha=H(d/'receipt.json'),learner_sha=r['learner_sha'],td_sha=r['td_sha'],rows=r['rows'],roots=r['roots'],terminal_points=r['terminal_points'],terminal_sha=r['terminal_sha'],tape_file=r['tape_file'],tape_sha=r['tape_sha'],board_area=r['board_area'],effective_area=r['effective_area'],root_files=r['root_files']))
 assert len(facts)==48
 dump(P/f'g{gen}'/'generation-manifest.json',dict(schema='r203-course-manifest-v1',generation=gen,registration_sha=H(P/'registration.json'),authorization_sha=H(ap),source=source,producer=auth['producer']['identity'],producer_checkpoint_sha=auth['producer']['sha'],producer_fp=auth['producer']['fp'],games=facts,rows=sum(q['rows']for q in facts),roots=sum(q['roots']for q in facts),all_natural=True,training_admission=False))
 print('MANIFEST',H(P/f'g{gen}'/'generation-manifest.json'),flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='register-maps':register()
 elif mode=='fixture':fixture()
 elif mode=='run':run(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
 elif mode=='stage-fixture':stage_fixture()
 elif mode=='archive-stage':archive_stage(int(sys.argv[2]))
 elif mode=='manifest':manifest(int(sys.argv[2]))
