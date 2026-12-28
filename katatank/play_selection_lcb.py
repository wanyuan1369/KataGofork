"""Restricted 2P scalar-utility adapter for upstream play-selection LCB.

Extract the original helper and complete LCB-after-root-reduction branch from
fixed checked KataGo files. No score/ownership/cosmetic pass bonus adaptation.
The caller supplies already reduced weights and the pre-reduction non-LCB
best-child weight; this module does not recompute either.
"""
import ctypes as C,hashlib,math,subprocess
from dataclasses import dataclass
from pathlib import Path
from katatank.node_stats_bridge import generate,ROOT
PIN='7c2d949c89872bcb040e8ee1189cd3193ee4a3bb'
SOURCES={
 'cpp/search/searchresults.cpp':('645e4e32102078e41ebde6698de0f2b54110070f','e319b39ccd8c8bafb54a92759baebbd0fc9aab7160d843adfaa5ed69b8594ecd'),
 'cpp/search/searchhelpers.cpp':('45c467c60df3667795e88111a7c7c3a6e50c3d0c','5e131aa10b7f4cd0e3f8eedb8f8fe592192f05afd6096f6545dee27c344c299d'),
 'cpp/search/searchnode.h':('cedbae37d40246585a35a83a08fe47d6185fee25','aba691088ea8f5fc75aa7c90b6d1149d6dab2345d2bc87ebeb22a7634f7c30fc'),
}
def exact_slice(path,start,end,first,last):
 p=ROOT/path;data=p.read_bytes();oid=subprocess.check_output(['git','-C',str(ROOT),'hash-object',str(p)],text=True).strip()
 if (oid,hashlib.sha256(data).hexdigest())!=SOURCES[path]:raise RuntimeError('pinned upstream source changed: '+path)
 s=''.join(data.decode().splitlines(keepends=True)[start-1:end])
 if not s.startswith(first) or not s.rstrip().endswith(last):raise RuntimeError('slice changed')
 return s
class _Stats(C.Structure):
 _fields_=[('visits',C.c_int64),('edgeVisits',C.c_int64)]+[(k,C.c_double) for k in ('weightSum','weightSqSum','utilityAvg','utilitySqAvg','scoreMeanAvg','scoreMeanSqAvg')]
@dataclass(frozen=True)
class ChildStats:
 visits:int
 edge_visits:int
 weight_sum:float
 weight_sq_sum:float
 utility_mean:float
 utility_sq_mean:float
 score_mean:float
 score_sq_mean:float
 @classmethod
 def from_snapshot(cls,snapshot,edge_visits):
  required=('visits','weightSum','weightSqSum','utilityAvg','utilitySqAvg','scoreMeanAvg','scoreMeanSqAvg','childWeight','childWeightSq')
  if any(k not in snapshot for k in required):raise ValueError('explicit weighted moments and native edge snapshot required')
  v=snapshot['visits']
  if not math.isfinite(v) or int(v)!=v or type(edge_visits) is not int:raise ValueError('invalid visits')
  z=cls(int(v),edge_visits,*[float(snapshot[k]) for k in required[1:7]])
  z.validate(1.)
  share=edge_visits/max(z.visits,1)
  if not math.isclose(snapshot['childWeight'],z.weight_sum*share,rel_tol=1e-12,abs_tol=1e-12) or not math.isclose(snapshot['childWeightSq'],z.weight_sq_sum*share*share,rel_tol=1e-12,abs_tol=1e-12):raise ValueError('edge visit count does not match native snapshot')
  # Current adapter supports only explicit unit win/loss utility. If caller
  # supplies the value-head statistic, require consistency rather than coercing.
  if 'winLossValueAvg' in snapshot and not math.isclose(snapshot['winLossValueAvg'],z.utility_mean,rel_tol=1e-9,abs_tol=1e-9):raise ValueError('not the tank win/loss-only utility')
  return z
 def validate(self,radius):
  if type(self.visits) is not int or type(self.edge_visits) is not int or not 0<=self.edge_visits<=self.visits:raise ValueError('invalid stable edge visits')
  W,Q,u,us,score,scoresq=self.weight_sum,self.weight_sq_sum,self.utility_mean,self.utility_sq_mean,self.score_mean,self.score_sq_mean
  if not all(math.isfinite(v) for v in (W,Q,u,us,score,scoresq)) or W<0 or Q<0 or abs(u)>radius+1e-9 or us<-1e-10 or us>radius*radius+1e-9 or us<u*u-1e-9:raise ValueError('invalid weighted moments')
  if W==0 or Q==0:
   if W!=0 or Q!=0:raise ValueError('inconsistent zero evidence')
  else:
   ess=W*W/Q
   if self.visits==0 or not math.isfinite(ess) or not 1-1e-8<=ess<=self.visits+1e-7:raise ValueError('not actual per-sample weighted statistics')
  return self
 def native(self):return _Stats(self.visits,self.edge_visits,self.weight_sum,self.weight_sq_sum,self.utility_mean,self.utility_sq_mean,self.score_mean,self.score_sq_mean)
@dataclass(frozen=True)
class Config:
 enabled:bool=False
 stdevs:float=5.
 min_visit_prop:float=.15
 use_non_buggy:bool=True
 win_loss_factor:float=1.
 static_score_factor:float=0.
 dynamic_score_factor:float=0.
 ending_bonus_points:float=0.
 def validate(self):
  if any(type(v) is not bool for v in (self.enabled,self.use_non_buggy)) or not math.isfinite(self.stdevs) or not 0<self.stdevs<=100 or not math.isfinite(self.min_visit_prop) or not 0<=self.min_visit_prop<=1:raise ValueError('invalid LCB config')
  if (self.win_loss_factor,self.static_score_factor,self.dynamic_score_factor,self.ending_bonus_points)!=(1.,0.,0.,0.):raise ValueError('only explicit unit win/loss utility, no Go score/ending bonus')
  return self
@dataclass(frozen=True)
class Result:
 weights:tuple
 lcb:tuple|None
 radii:tuple|None
 best_eligible_index:int|None
 computed:bool

def build(directory):
 d=Path(directory).resolve();d.mkdir(parents=True,exist_ok=True);generate(d)
 (d/'lcb_helpers.inc').write_text(exact_slice('cpp/search/searchhelpers.cpp',566,617,'void Search::getSelfUtilityLCBAndRadiusZeroVisits','}'))
 (d/'lcb_selection.inc').write_text(exact_slice('cpp/search/searchresults.cpp',197,243,'  //Now compute play selection values taking into account LCB','}'))
 lib=d/'libkt_play_selection_lcb.so'
 subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC','-I',str(d),str(ROOT/'katatank/cpp/play_selection_lcb.cpp'),'-o',str(lib)],check=True)
 dll=C.CDLL(str(lib));D=C.c_double;I=C.c_int
 dll.kt_lcb_apply.argtypes=[I,C.POINTER(_Stats),C.POINTER(D),D,D,D,I,I,I,I,I,C.POINTER(D),C.POINTER(D),C.POINTER(D)]
 dll.kt_lcb_apply.restype=I
 return dll

def apply_lcb(dll,values,children,non_lcb_best_weight,config=Config(),*,player_count,seat,stats_perspective,always_compute=False,never_use=False):
 """Current 2P marginal arm snapshots already signed for their own seat.

 Zero visits/edge weight uses upstream fallback. Missing/mismatched native
 moments fail closed. Do not pass raw visit targets as the weighted evidence.
 Result values remain pre-prune/pre-scale; upstream remainder is caller's job.
 """
 config.validate()
 if player_count!=2 or type(seat) is not int or seat not in (0,1) or stats_perspective!='seat-self':raise ValueError('requires 2P seat-self scalar utility')
 if type(always_compute) is not bool or type(never_use) is not bool:raise ValueError('flags')
 v=tuple(float(x) for x in values);n=len(v)
 if n!=len(children) or n>362 or any(not math.isfinite(x) or x<0 for x in v) or not math.isfinite(non_lcb_best_weight) or (n and non_lcb_best_weight<0):raise ValueError('weights or shape')
 for z in children:
  if not isinstance(z,ChildStats):raise ValueError('explicit ChildStats required, not visits')
  z.validate(1.)
 computed=not never_use and (always_compute or (config.enabled and n>0))
 if not n:return Result(v,() if computed else None,() if computed else None,None,computed)
 if not computed:return Result(v,None,None,None,False)
 d=C.c_double;arr=(_Stats*n)(*(z.native() for z in children));weights=(d*n)(*v);out=(d*n)();l=(d*n)();r=(d*n)()
 rc=dll.kt_lcb_apply(n,arr,weights,non_lcb_best_weight,config.stdevs,config.min_visit_prop,int(config.enabled),int(config.use_non_buggy),int(always_compute),int(never_use),1,out,l,r)
 if rc or not all(math.isfinite(x) for x in (*out,*l,*r)):raise RuntimeError('LCB native branch rejected')
 # Diagnostic only; exact native branch already adjusted weights.
 best=None
 for i,x in enumerate(v):
  if x>0 and x>=config.min_visit_prop*non_lcb_best_weight and (best is None or l[i]>l[best]):best=i
 return Result(tuple(out),tuple(l),tuple(r),best,True)
