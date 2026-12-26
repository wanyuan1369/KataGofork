"""Original child reweighting and aggregation, with explicit evaluated self input.
No invented value model. Cache, subtree bias, visit cap and search recursion are pending.
"""
import ctypes as C
from pathlib import Path
import subprocess,math
from katatank.node_stats_bridge import generate,exact_slice,ROOT

class Child(C.Structure):
    _fields_=[("visits",C.c_int64)]+[(k,C.c_double) for k in ("winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg","utilityAvg","utilitySqAvg","weightSum","weightSqSum","weightAdjusted","policy")]
class Params(C.Structure):
    _fields_=[(k,C.c_double) for k in ("valueWeightExponent","noisePruneUtilityScale","noisePruningCap","chosenMoveSubtract","chosenMovePrune")]+[("useNoisePruning",C.c_int),("rootNoiseEnabled",C.c_int),("isRoot",C.c_int)]
def build_backup(directory):
    d=Path(directory).resolve();generate(d)
    deps={"cpp/search/distributiontable.h":"4866f200e57889052ecec41cf4407be93cf4e538",
          "cpp/search/distributiontable.cpp":"81168464b296d4e117e9fc84d575d57cc311b80a",
          "cpp/core/fancymath.h":"5155450ac95f79198425ddd412e98c4f5d45157d",
          "cpp/core/fancymath.cpp":"4481ae4636bf4a191d748dc663041aca7bfd010c",
          "cpp/search/search.cpp":"739bbe61fb2556fb71a5c77335f1c1cd664dc817"}
    for p,oid in deps.items():
        if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/p)],text=True).strip()!=oid:
            raise RuntimeError("official source mismatch: "+p)
    more=exact_slice("cpp/search/searchnode.h",93,106,"struct MoreNodeStats {","};")
    more_impl=exact_slice("cpp/search/searchnode.cpp",66,73,"MoreNodeStats::MoreNodeStats()","{}")
    adjust=exact_slice("cpp/search/searchupdatehelpers.cpp",428,565,"void Search::downweightBadChildrenAndNormalizeWeight(","}")
    root_adjust=exact_slice("cpp/search/searchupdatehelpers.cpp",217,249,"  //Always tracks","}")
    # Noise and root reweighting retains original logic. Supply the evaluator's
    # already-computed policy array by action index, and direct utility/weight.
    aggregate=exact_slice("cpp/search/searchupdatehelpers.cpp",251,274,"  double winLossValueSum","}")
    self_add=exact_slice("cpp/search/searchupdatehelpers.cpp",327,337,"    double weight = computeWeightFromNNOutput(nnOutput);","}")
    averages=exact_slice("cpp/search/searchupdatehelpers.cpp",339,345,"  double winLossValueAvg",";")
    math_src="".join((ROOT/"cpp/core/fancymath.cpp").read_text().splitlines(keepends=True)[10:116])
    ctor="".join((ROOT/"cpp/search/search.cpp").read_text().splitlines(keepends=True)[132:139])
    cpp=d/"upstream_backup.cpp"
    cpp.write_text(r'''
#include "upstream_tank_stats.hpp"
#include "search/distributiontable.h"
#include "core/fancymath.h"
#include <cmath>
#include <cassert>
#include <vector>
#include <memory>
using namespace std;
'''+math_src+r'''
namespace KTBackup {
using KataTankStats::NodeStats;
using Loc=int;
struct Board {static constexpr Loc NULL_LOC=-1;};
enum {C_EMPTY=0};
namespace NNPos {constexpr int MAX_NN_POLICY_SIZE=362;}
'''+more+more_impl+r'''
struct Params {
 double valueWeightExponent,noisePruneUtilityScale,noisePruningCap,chosenMoveSubtract,chosenMovePrune;
 int useNoisePruning,rootNoiseEnabled,isRoot;
};
struct SearchParams : Params {bool antiMirror=false;};
struct NNOutput {
 vector<float> policy;
 const float* getPolicyProbsMaybeNoised() const {return policy.data();}
 double weight;
};
struct SearchNode {
 NNOutput nn;
 const NNOutput* getNNOutput() const {return &nn;}
};
struct Search {
 SearchParams searchParams;
 int mirroringPla=C_EMPTY;
 DistributionTable* valueWeightDistribution=nullptr;
 static constexpr double VALUE_WEIGHT_DEGREES_OF_FREEDOM=3.0;
 int getPos(Loc p) const {return p;}
 double computeWeightFromNNOutput(const NNOutput* out) const {return out->weight;}
 void downweightBadChildrenAndNormalizeWeight(int,double,double,double,double,vector<MoreNodeStats>&) const;
 double pruneNoiseWeight(vector<MoreNodeStats>&,int,double,const double*) const;
 Search(const Params& p):searchParams{p,false} {
'''+ctor+r'''
 }
 ~Search(){delete valueWeightDistribution;}
 void aggregate(vector<MoreNodeStats>& statsBuf,SearchNode& node,
 double winProb,double lossProb,double noResultProb,double scoreMean,double scoreMeanSq,
 double lead,double utility,double* out) const {
 int numGoodChildren=static_cast<int>(statsBuf.size());
 bool isRoot=searchParams.isRoot;
 double origTotalChildWeight=0;
 for(const auto& item:statsBuf) origTotalChildWeight+=item.weightAdjusted;
'''+root_adjust+aggregate+r'''
 {
 const NNOutput* nnOutput=node.getNNOutput();
'''+self_add+averages+r'''
 out[0]=winLossValueAvg;out[1]=noResultValueAvg;out[2]=scoreMeanAvg;out[3]=scoreMeanSqAvg;
 out[4]=leadAvg;out[5]=utilityAvg;out[6]=utilitySqAvg;out[7]=weightSum;out[8]=weightSqSum;
 }
};
'''+adjust+r'''
}
struct Child {
 int64_t visits;
 double winLossValueAvg,noResultValueAvg,scoreMeanAvg,scoreMeanSqAvg,leadAvg,utilityAvg,utilitySqAvg,weightSum,weightSqSum,weightAdjusted,policy;
};
extern "C" int kt_backup(const KTBackup::Params* p,const Child* c,int n,const double* self,double selfWeight,double* out,double* weights) {
 if(!p||!self||!out||n<0||n>362||selfWeight<=0||!isfinite(selfWeight))return -1;
 try {
  KTBackup::Search s(*p);KTBackup::SearchNode node;node.nn.weight=selfWeight;
  vector<KTBackup::MoreNodeStats> buf(n);
  for(int i=0;i<n;i++){
   auto& m=buf[i];const auto& v=c[i];
   m.stats.visits=v.visits;m.stats.winLossValueAvg=v.winLossValueAvg;
   m.stats.noResultValueAvg=v.noResultValueAvg;m.stats.scoreMeanAvg=v.scoreMeanAvg;
   m.stats.scoreMeanSqAvg=v.scoreMeanSqAvg;m.stats.leadAvg=v.leadAvg;
   m.stats.utilityAvg=v.utilityAvg;m.stats.utilitySqAvg=v.utilitySqAvg;
   m.stats.weightSum=v.weightSum;m.stats.weightSqSum=v.weightSqSum;
   m.selfUtility=v.utilityAvg;m.weightAdjusted=v.weightAdjusted;m.prevMoveLoc=i;
   node.nn.policy.push_back(static_cast<float>(v.policy));
  }
  s.aggregate(buf,node,self[0],self[1],self[2],self[3],self[4],self[5],self[6],out);
  for(int i=0;i<n;i++)weights[i]=buf[i].weightAdjusted;
  return 0;
 } catch(...) {return -1;}
}
''')
    lib=d/"libkt_backup.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC","-I",str(d),"-I",str(ROOT/"cpp"),str(cpp),str(ROOT/"cpp/search/distributiontable.cpp"),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));D=C.c_double
    dll.kt_backup.argtypes=[C.POINTER(Params),C.POINTER(Child),C.c_int,C.POINTER(D),D,C.POINTER(D),C.POINTER(D)]
    dll.kt_backup.restype=C.c_int
    return dll

def aggregate(dll,params,children,self_values,self_weight):
    if len(children)>362 or len(self_values)!=7 or not math.isfinite(self_weight) or self_weight<=0:raise ValueError("invalid aggregation input")
    if any(not math.isfinite(x) for x in self_values) or any(not math.isfinite(getattr(params,k)) or getattr(params,k)<0 for k,t in Params._fields_):raise ValueError("invalid parameters")
    if params.useNoisePruning and params.noisePruneUtilityScale<=0:raise ValueError("noise scale")
    for c in children:
        if c.visits<=0 or c.weightSum<=0 or c.weightAdjusted<=0 or c.weightSqSum<0 or not 0<=c.policy<=1 or any(not math.isfinite(getattr(c,k)) for k,t in Child._fields_):raise ValueError("invalid child")
    # Guard the original normalization's preconditions; do not silently modify it.
    if children and params.isRoot and params.rootNoiseEnabled and not params.useNoisePruning:
        largest=max(c.weightAdjusted for c in children)
        if not any(c.weightAdjusted>=min(params.chosenMovePrune,largest/64) and c.weightAdjusted>min(params.chosenMoveSubtract,largest/64) for c in children):raise ValueError("all children pruned")
    a=(Child*len(children))(*children);s=(C.c_double*7)(*self_values);out=(C.c_double*9)();weights=(C.c_double*len(children))()
    if dll.kt_backup(C.byref(params),a,len(children),s,self_weight,out,weights)!=0:raise RuntimeError("aggregation failed")
    return tuple(out),tuple(weights)
