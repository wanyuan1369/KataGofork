"""Opt-in offline 2P root-prior bridge. Original pinned C++ alpha shaping,
temperature arithmetic, gamma draws and mixture. Never touch NN-output cache.
Tensor masks are explicit because our illegal and legal-zero entries may both
be 0. User-supplied own simulation seed only. No game strength claim.
"""
import ctypes as C,hashlib,math,subprocess,tempfile
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
OID='45c467c60df3667795e88111a7c7c3a6e50c3d0c'
F=C.POINTER(C.c_float);B=C.POINTER(C.c_ubyte);D=C.POINTER(C.c_double)
def blob(x):return hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()
def compile_at(out,root=BASE):
 root=Path(root);out=Path(out);sp=root/'cpp/search/searchhelpers.cpp';raw=sp.read_bytes()
 if blob(raw)!=OID:raise ValueError('original root helper source changed; review before using')
 t=raw.decode();ab=t.index('void Search::computeDirichletAlphaDistribution');ae=t.index('std::shared_ptr<NNOutput>* Search::maybeAddPolicyNoiseAndTemp',ab)
 tb=t.index('    double maxValue = 0.0;',ae);te=t.index('\n  }\n\n  if(searchParams.rootNoiseEnabled)',tb)
 # Use the exact functions and the exact numeric root-temperature loop.
 # Interpolation in a Go board is deliberately NOT mapped to tank time.
 src="""#include "core/rand.h"
#include "core/global.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
using std::log;using std::exp;
#undef testAssert
#define testAssert(x) do {if(!(x)) throw std::runtime_error("assert");}while(0)
struct SearchParams{double rootDirichletNoiseTotalConcentration,rootDirichletNoiseWeight;};
namespace NNPos {constexpr int MAX_NN_POLICY_SIZE=37;}
struct Search{static void computeDirichletAlphaDistribution(int,const float*,double*);static void addDirichletNoise(const SearchParams&,Rand&,int,float*);};
"""+t[ab:ae]+"""
static void applyTemp(int policySize,float* noisedPolicyProbs,double rootPolicyTemperature){
"""+t[tb:te]+"""
}
extern "C" __attribute__((visibility("default"))) void* kt_root_create(uint64_t seed){try{return new Rand(seed);}catch(...){return nullptr;}}
extern "C" __attribute__((visibility("default"))) void kt_root_destroy(void* p){delete static_cast<Rand*>(p);}
extern "C" __attribute__((visibility("default"))) int kt_root(void* ctx,int n,const float* raw,const unsigned char* legal,int root,double temp,int noise,double concentration,double mix,float* tinted,double* alpha,float* out){
 try {
  if(!ctx || n<=0 || n>37 || !std::isfinite(temp) || temp<=0 || !std::isfinite(concentration) || !(concentration>0) || !std::isfinite(mix) || !(mix>=0 && mix<=1)) return 1;
  double sum=0;int count=0;
  for(int i=0;i<n;i++){if(legal[i]>1 || !std::isfinite(raw[i]) || raw[i]<0 || (!legal[i] && raw[i]!=0))return 2;
    tinted[i]=legal[i]?raw[i]:-1.0f; alpha[i]=0;sum+=raw[i];count+=legal[i];}
  if(!count||std::abs(sum-1.0)>2e-6) return 3;
  if(root && temp!=1.0)applyTemp(n,tinted,temp);
  for(int i=0;i<n;i++)out[i]=tinted[i];
  if(root && noise){
   Search::computeDirichletAlphaDistribution(n,tinted,alpha); Search::addDirichletNoise(SearchParams{concentration,mix},*static_cast<Rand*>(ctx),n,out);
  }
  for(int i=0;i<n;i++) {if(!legal[i]){out[i]=tinted[i]=0;alpha[i]=0;}
   if(!std::isfinite(out[i]) || !std::isfinite(tinted[i]) || !std::isfinite(alpha[i])) return 5; }
  return 0;
 } catch(...) {return 4;}
}
"""
 out.mkdir(parents=True,exist_ok=True);cpp=out/'bridge.cpp';cpp.write_text(src);target=out/'root-prior.so'
 inputs=[root/'cpp/core'/name for name in ('rand.cpp','rand_helpers.cpp','global.cpp','hash.cpp','sha2.cpp','md5.cpp','timer.cpp','datetime.cpp')]
 subprocess.run(['g++','-std=c++17','-O2','-fPIC','-fvisibility=hidden','-ffunction-sections','-fdata-sections','-shared','-Wl,--gc-sections','-Wl,-z,defs','-I',str(root/'cpp'),str(cpp),*map(str,inputs),'-o',str(target)],check=True)
 return target
class Stream:
 def __init__(self,library,seed):
  if type(seed) is not int or not 0<=seed<2**64:raise ValueError('explicit own uint64 experiment seed required')
  self.d=C.CDLL(str(Path(library).resolve()));self.d.kt_root_create.argtypes=[C.c_uint64];self.d.kt_root_create.restype=C.c_void_p
  self.d.kt_root_destroy.argtypes=[C.c_void_p];self.d.kt_root.argtypes=[C.c_void_p,C.c_int,F,B,C.c_int,C.c_double,C.c_int,C.c_double,C.c_double,F,D,F];self.d.kt_root.restype=C.c_int
  self.ptr=self.d.kt_root_create(seed);self.seed=seed;self.calls=0;self.noise_calls=0
  if not self.ptr:raise RuntimeError('create')
 def close(self):
  if self.ptr:self.d.kt_root_destroy(self.ptr);self.ptr=None
 def apply(self,prior,legal,*,is_root,temp,noise,concentration=10.83,mix=.25):
  # For a noised root, keep this returned view in the root node only; call once
  # at actual root creation. A fresh call intentionally advances the stream.
  if type(is_root) is not bool or type(noise) is not bool or not all(math.isfinite(x) for x in (temp,concentration,mix)) or temp<=0 or concentration<=0 or not 0<=mix<=1:raise ValueError("invalid parameters")
  n=len(prior)
  if not self.ptr or n!=len(legal) or not 1<=n<=37 or any(x not in (0,1,False,True) for x in legal):raise ValueError('invalid input')
  f=C.c_float*n;rr=f(*prior);l=(C.c_ubyte*n)(*[int(x) for x in legal]);t=f();a=(C.c_double*n)();o=f()
  if self.d.kt_root(self.ptr,n,rr,l,bool(is_root),float(temp),bool(noise),float(concentration),float(mix),t,a,o):raise ValueError('invalid input or original bridge error')
  idx=self.calls;self.calls+=1
  draw=self.noise_calls if is_root and noise else None
  self.noise_calls+=int(draw is not None)
  return dict(raw=list(rr),post_temperature=list(t),alpha_fraction=list(a),root_policy=list(o),legal=list(map(bool,legal)),is_root=bool(is_root),temperature=float(temp),noise=bool(noise),concentration=float(concentration),mix=float(mix),seed=self.seed,call=idx,noise_call=draw,source_blob=OID)
