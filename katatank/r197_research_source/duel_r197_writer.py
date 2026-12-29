"""R197 research-only postgame writer. Upstream C++ numeric blocks are run directly.
No Go outcome-derived position/lead, reanalysis, asymmetric, reduceVisits or tree carry.
Own two-player arcade seats use effective_area=361, one seat sequence per joint root."""
from pathlib import Path
import ctypes as C
import ast, hashlib, json, subprocess, math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE='7c2d949c89872bcb040e8ee1189cd3193ee4a3bb'
LIVE='16c74994afef323d2de715f671547410fe948504'
PINS={'cpp/program/play.cpp':'0cf3f02e5c6cdfec4a1d42574006e51169e41010','cpp/search/searchresults.cpp':'645e4e32102078e41ebde6698de0f2b54110070f','cpp/dataio/trainingwrite.cpp':'8a77a7efc101252bf66ae3f16a36f65fc0d71294','cpp/configs/training/selfplay1.cfg':'100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb'}
PINS.update({'cpp/dataio/trainingwrite.h':'7a250f4fe5ad4f966205cf3d827222e8f01fee92','cpp/program/playsettings.cpp':'b20cd826c8e66c132c24b1d2e2112000eaa0e10d','cpp/core/rand.h':'37c1e7ea6b975f2c7725b0b88287a7d37bcbc10e','cpp/core/rand.cpp':'16ebce2f0426cd9112a8c60ce44bad00f9417c7e','cpp/core/rand_helpers.cpp':'1d97fbc236e38775296e98783b8685832d655749','python/selfplay/shuffle.sh':'e1039f767cf0d10b00f529b4d828cf0f475ead95','python/selfplay/synchronous_loop.sh':'2120a2abd04517811b1b66db2436533359ea0c19'})
SHUFFLE={BASE:'25c11680e0a61f47c3863e8ebf67464505d30cd1',LIVE:'d5b9bb32db97719e0fb189c193bda89efbb05dc8'}
D=C.POINTER(C.c_double); F=C.POINTER(C.c_float)
def need(ok,msg):
 if not ok:raise ValueError(msg)
def sha(p):return hashlib.file_digest(Path(p).open('rb'),'sha256').hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True)
def source_check():
 for path,oid in PINS.items():
  need(all(git('rev-parse',f'{ref}:{path}').strip()==oid for ref in (BASE,LIVE,'HEAD')) and git('hash-object',path).strip()==oid,'source drift '+path)
 for ref,oid in SHUFFLE.items():need(git('rev-parse',ref+':python/shuffle.py').strip()==oid,'shuffle pin')
 return dict(base=BASE,live=LIVE,head=git('rev-parse','HEAD').strip(),pins=PINS,shuffle=SHUFFLE)
def block(text,start,end):
 a=text.index(start);b=text.index(end,a);return text[a:b]
def build(out):
 source_check();out=Path(out);out.mkdir(parents=True,exist_ok=True)
 play=(ROOT/'cpp/program/play.cpp').read_text();sr=(ROOT/'cpp/search/searchresults.cpp').read_text()
 # Reuse exact KL/forward-looking backward mixture, and exact postgame
 # reweighting block with explicitly disabled Go reanalysis.
 vk=block(play,'static double valueSurpriseKL(', '//After a game finishes, select some')
 weights=block(play,'    if(playSettings.policySurpriseDataWeight > 0 || playSettings.valueSurpriseDataWeight > 0) {','    //Also evaluate all the side positions')
 policy=block(sr,'  double sumPlaySelectionValues = 0.0;','  double policyEntropy = 0.0;')
 src='''#include "core/rand.h"
#include <cmath>
#include <algorithm>
#include <vector>
#include <cassert>
using std::vector;using std::log;
#undef testAssert
#define testAssert(x) assert(x)
struct ReportedSearchValues {double winValue,lossValue,noResultValue;};
struct ValueTargets {float win,loss,noResult;};
struct Settings {double policySurpriseDataWeight=.5,valueSurpriseDataWeight=.1;bool useReanalyze=false;};
struct Reanalysis {bool wasReanalyzed=false;};
struct Game {vector<float> targetWeightByTurn;vector<double> policySurpriseByTurn;vector<Reanalysis> reanalysisByTurn;};
'''+vk+'''
extern "C" __attribute__((visibility("default"))) double policy_kl(int n,const double* weights,const float* policyProbsFromNNBuf){
 vector<int> locs(n);vector<double> playSelectionValues(weights,weights+n);
 for(int i=0;i<n;i++)locs[i]=i;
 auto getPos=[](int x){return x;};
'''+policy+'''
return std::max(0.0,surprise);
}
extern "C" __attribute__((visibility("default"))) void value_kl(int n,const double* values,const double* raw,int area,double* output){
 vector<ValueTargets> v;vector<ReportedSearchValues> r;vector<double> out;
 for(int i=0;i<=n;i++)v.push_back({(float)values[3*i],(float)values[3*i+1],(float)values[3*i+2]});
 for(int i=0;i<n;i++)r.push_back({raw[3*i],raw[3*i+1],raw[3*i+2]});
 computeValueSurpriseByTurn(out,v,r,area,false);
 std::copy(out.begin(),out.end(),output);
}
extern "C" __attribute__((visibility("default"))) void weight(int n,const float* initial,const double* p,const double* v,float* output){
 Game game;Game* gameData=&game;Settings playSettings;
 game.targetWeightByTurn=vector<float>(initial,initial+n);
 game.policySurpriseByTurn=vector<double>(p,p+n);
 game.reanalysisByTurn.resize(n);
 vector<bool> wasCheapSearchByTurn(n,false);vector<double> valueSurpriseByTurn(v,v+n);
'''+weights+'''
std::copy(game.targetWeightByTurn.begin(),game.targetWeightByTurn.end(),output);
}
extern "C" __attribute__((visibility("default"))) void resolve(int n,const float* weights,uint64_t seed,int* rows,double* draws){
 Rand gameRand(seed);
 for(int i=0;i<n;i++){
 float w=std::max(weights[i],0.0f), floored=floor(w), excess=w-floored;
 // Exact upstream Rand::nextBool is nextDouble()<prob; keep draw in receipt.
 double u=gameRand.nextDouble();draws[i]=u;
 rows[i]=(int)(u<excess?floored+1:floored);
 }
}
'''
 cpp=out/'writer.cpp';cpp.write_text(src); so=out/'writer.so'
 inp=[ROOT/'cpp/core'/x for x in ('rand.cpp','rand_helpers.cpp','global.cpp','hash.cpp','sha2.cpp','md5.cpp','timer.cpp','datetime.cpp')]
 cmd=['g++','-std=c++17','-O2','-fPIC','-fvisibility=hidden','-ffunction-sections','-fdata-sections','-shared','-Wl,--gc-sections','-Wl,-z,defs','-I',str(ROOT/'cpp'),str(cpp),*map(str,inp),'-o',str(so)]
 subprocess.run(cmd,check=True)
 return so
def load(path):
 dll=C.CDLL(str(Path(path).resolve()))
 dll.policy_kl.argtypes=[C.c_int,D,F];dll.policy_kl.restype=C.c_double
 dll.value_kl.argtypes=[C.c_int,D,D,C.c_int,D];dll.value_kl.restype=None
 dll.weight.argtypes=[C.c_int,F,D,D,F];dll.weight.restype=None
 dll.resolve.argtypes=[C.c_int,F,C.c_uint64,C.POINTER(C.c_int),D];dll.resolve.restype=None
 return dll
def prob(v):return np.isfinite(v).all() and np.all(v>=0) and np.allclose(np.sum(v,axis=-1),1,rtol=0,atol=2e-6)
def arr(x,dtype):return np.ascontiguousarray(x,dtype=dtype)
def dp(x):return x.ctypes.data_as(D)
def fp(x):return x.ctypes.data_as(F)
def value_seq(wl,nr,points):
 wl,nr=map(lambda x:arr(x,np.float64),(wl,nr));need(wl.shape==nr.shape and wl.ndim==1 and np.isfinite(wl).all() and np.isfinite(nr).all() and np.all(abs(wl)<=1+1e-6) and np.all(abs(nr)<=1e-7) and points in (0,50,100),'2P value sequence')
 w=(np.clip(wl,-1,1)+1)/2
 return arr(np.vstack([np.column_stack([w,1-w,np.zeros_like(w)]),[points/100,1-points/100,0]]),np.float64)
def write_seat(dll,base,behavior,prior,legal,raw_value,wl,nr,points,seed):
 b=arr(base,np.float32);w=arr(behavior,np.float64);p=arr(prior,np.float32);m=np.asarray(legal);raw=arr(raw_value,np.float64);n=len(b)
 need(b.shape==(n,) and n>0 and np.isin(b,[0,1]).all() and w.shape==p.shape==m.shape and w.ndim==2 and len(w)==n and m.dtype==bool and np.isfinite(w).all() and np.all(w>=0) and np.all(w.sum(axis=1)>0) and not np.any(w[~m]) and not np.any(p[~m]) and prob(p) and raw.shape==(n,3) and prob(raw),'writer input support')
 need(type(seed)==int and 0<=seed<2**64,'explicit writer seed')
 vals=value_seq(wl,nr,points);need(len(vals)==n+1,'seat trajectory length')
 pol=arr([dll.policy_kl(w.shape[1],dp(w[i]),fp(p[i])) for i in range(n)],np.float64)
 value=np.zeros(n,np.float64);dll.value_kl(n,dp(vals),dp(raw),361,dp(value))
 weight=np.zeros(n,np.float32);dll.weight(n,fp(b),dp(pol),dp(value),fp(weight))
 need(np.isfinite(weight).all() and np.all(weight>=0),'weights')
 resolved=np.zeros(n,np.int32);draws=np.zeros(n,np.float64);dll.resolve(n,fp(weight),seed,resolved.ctypes.data_as(C.POINTER(C.c_int)),dp(draws))
 need(np.array_equal(resolved,np.floor(weight).astype(np.int32)+(draws<weight-np.floor(weight))) and not np.any(draws>=1) and not np.any(draws<0),'original fractional resolution')
 return dict(policy_kl=pol,value_kl=value,base=b,unrounded=weight,draws=draws,copies=resolved,values=vals)
def original_shuffle(seed,ids,keep):
 # Exact function bodies in both versions; separate scoped RandomState,
 # versus production OS-entropy reseeding. Same permutation math.
 fn=['assert_batch_dim_matches','joint_shuffle_take_first_n','compute_desired_num_rows']
 envs=[]
 for ref in (BASE,LIVE):
  text=git('show',ref+':python/shuffle.py');tree=ast.parse(text);lines=text.splitlines(keepends=True)
  from typing import Sequence
  env={'np':np,'Sequence':Sequence}
  for name in fn:
   nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name];need(len(nodes)==1,'shuffle AST')
   node=nodes[0];exec(compile(''.join(lines[node.lineno-1:node.end_lineno]),ref+':shuffle.py','exec'),env)
  envs.append(env)
 # Replace module-level RNG with independent RandomState, no global perturbation.
 from types import SimpleNamespace
 result=[]
 for e in envs:
  rng=np.random.RandomState(seed);e['np']=SimpleNamespace(random=rng)
  result.append(e['joint_shuffle_take_first_n'](keep,[np.asarray(ids,dtype=np.int64)])[0])
 need(np.array_equal(*result),'upstream shuffle numerical drift')
 return result[0]
def window_size(total,minimum=192,scale=96):
 need(total>=minimum,'insufficient actual written rows')
 # exact function, twice and compare; newest files whole inclusion at caller.
 out=[]
 for ref in (BASE,LIVE):
  text=git('show',ref+':python/shuffle.py');node=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='compute_desired_num_rows')
  env={};exec(compile(''.join(text.splitlines(keepends=True)[node.lineno-1:node.end_lineno]),ref+':shuffle.py','exec'),env)
  out.append(env['compute_desired_num_rows'](total,minimum,0,.65,.4,scale,None))
 need(out[0]==out[1],'window drift')
 return out[0]
