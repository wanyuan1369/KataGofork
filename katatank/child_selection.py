"""Compile exact upstream existing/new child scoring and wide-root noise.
The ABI is deliberately isolated, with no Go-specific pass/mirror/hint action.
This is not the full child traversal or simultaneous-action policy.
"""
import ctypes as C
from pathlib import Path
import subprocess
import math
from katatank.node_stats_bridge import generate,ROOT
from katatank.puct_bridge import SOURCE,SOURCE_OID

class Params(C.Structure):
    _fields_=[(name,C.c_double) for name in (
        "numVirtualLossesPerThread","winLossUtilityFactor","staticScoreUtilityFactor",
        "dynamicScoreUtilityFactor","futileVisitsThreshold","rootDesiredPerChildVisitsCoeff","wideRootNoise")]
class Input(C.Structure):
    _fields_=[("visits",C.c_int64),("edgeVisits",C.c_int64),("virtualLosses",C.c_int32)]+[(name,C.c_double) for name in (
        "weight","utility","scoreMean","scoreMeanSq","scale","totalWeight","fpu","parentWeightPerVisit","maxChildWeight","upperBoundVisitsLeft","gaussian")]+[("policy",C.c_float)]+[(name,C.c_int) for name in ("white","root","countEdgeVisit","duringSearch","noiseDraw","existing")]

def build_selection(directory):
    d=Path(directory).resolve();generate(d)
    oid=subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(SOURCE)],text=True).strip()
    if oid!=SOURCE_OID:raise RuntimeError("original exploration source changed")
    lines=SOURCE.read_text().splitlines(keepends=True)
    selection="".join(lines[81:227]);score="".join(lines[37:54])
    if not selection.startswith("static void maybeApplyWideRootNoise(") or not selection.rstrip().endswith("}") or not score.startswith("double Search::getExploreSelectionValue("):
        raise RuntimeError("selection slice boundary mismatch")
    cpp=d/"upstream_child_selection.cpp"
    cpp.write_text(r'''
#include "upstream_tank_stats.hpp"
#include <cmath>
#include <stdexcept>
namespace KTSelect {
using std::sqrt;
using std::pow;
using Loc=int;
enum Player {P_WHITE,P_BLACK};
struct Board {static constexpr Loc NULL_LOC=-1;};
struct SearchNode;
struct SearchChildPointer {
 const SearchNode* getIfAllocated() const {return nullptr;}
 int64_t getEdgeVisits() const {return 0;}
};
struct ConstSearchNodeChildrenReference {
 int getCapacity() const {return 0;}
 const SearchChildPointer& operator[](int) const {throw std::logic_error("hint children unavailable");}
};
struct SearchNode {
 KataTankStats::NodeStatsAtomic stats;
 std::atomic<int32_t> virtualLosses{0};
 Player nextPla=P_WHITE;
 ConstSearchNodeChildrenReference getChildren() const {return {};}
};
struct SearchParams {
 double numVirtualLossesPerThread,winLossUtilityFactor,staticScoreUtilityFactor,dynamicScoreUtilityFactor;
 double futileVisitsThreshold,rootDesiredPerChildVisitsCoeff,wideRootNoise;
};
struct RandFixture {
 bool outcome; double gaussian;
 bool nextBool(double) {return outcome;}
 double nextGaussian() {return gaussian;}
};
struct SearchThread {double upperBoundVisitsLeft; RandFixture rand;};
struct Search {
 SearchParams searchParams;
 const SearchNode* rootNode=nullptr;
 Loc rootHintLoc=Board::NULL_LOC;
 static constexpr double POLICY_ILLEGAL_SELECTION_VALUE=-1e50;
 static constexpr double FUTILE_VISITS_PRUNE_VALUE=-1e40;
 int getPos(Loc l) const {return l;}
 // A tank has no Go pass score bonus; Go-only hooks cannot be invoked here.
 double getEndingWhiteScoreBonus(const SearchNode&,Loc) const {return 0;}
 double getScoreUtilityDiff(double,double,double) const {throw std::logic_error("score bonus unavailable");}
 void maybeApplyAntiMirrorPolicy(float&,Loc,const float*,Player,SearchThread*) const {throw std::logic_error("Go mirror unavailable");}
 void maybeApplyAntiMirrorForcedExplore(double&,double,Loc,const float*,double,double,Player,SearchThread*,const SearchNode&) const {throw std::logic_error("Go mirror unavailable");}
 double getExploreSelectionValue(double,double,double,double,Player) const;
 double getExploreSelectionValueOfChild(const SearchNode&,const float*,const SearchNode*,Loc,double,double,int64_t,double,double,double,bool,bool,double,bool,SearchThread*) const;
 double getNewExploreSelectionValue(const SearchNode&,double,float,double,double,double,bool,SearchThread*) const;
};
'''+score+selection+r'''
}
struct Input {
 int64_t visits,edgeVisits;
 int32_t virtualLosses;
 double weight,utility,scoreMean,scoreMeanSq,scale,totalWeight,fpu,parentWeightPerVisit,maxChildWeight,upperBoundVisitsLeft,gaussian;
 float policy;
 int white,root,countEdgeVisit,duringSearch,noiseDraw,existing;
};
extern "C" int kt_child_score(const KTSelect::SearchParams* p,const Input* a,double* out) {
 if(!p||!a||!out)return -1;
 try {
  KTSelect::SearchNode parent,child;
  parent.nextPla=a->white?KTSelect::P_WHITE:KTSelect::P_BLACK;
  child.stats.visits.store(a->visits);child.stats.weightSum.store(a->weight);
  child.stats.utilityAvg.store(a->utility);child.stats.scoreMeanAvg.store(a->scoreMean);
  child.stats.scoreMeanSqAvg.store(a->scoreMeanSq);child.virtualLosses.store(a->virtualLosses);
  KTSelect::Search s{*p};s.rootNode=a->root?&parent:nullptr;
  KTSelect::SearchThread t{a->upperBoundVisitsLeft,{a->noiseDraw!=0,a->gaussian}};
  if(a->existing)
   *out=s.getExploreSelectionValueOfChild(parent,&a->policy,&child,0,a->scale,a->totalWeight,a->edgeVisits,a->fpu,0,a->parentWeightPerVisit,a->duringSearch!=0,false,a->maxChildWeight,a->countEdgeVisit!=0,&t);
  else
   *out=s.getNewExploreSelectionValue(parent,a->scale,a->policy,a->fpu,a->parentWeightPerVisit,a->maxChildWeight,a->countEdgeVisit!=0,&t);
  return 0;
 } catch(...) {return -1;}
}
''')
    lib=d/"libkt_child_selection.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC","-I",str(d),str(cpp),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));dll.kt_child_score.argtypes=[C.POINTER(Params),C.POINTER(Input),C.POINTER(C.c_double)];dll.kt_child_score.restype=C.c_int
    return dll

def evaluate(dll,params,inputs):
    if inputs.visits<0 or inputs.edgeVisits<0 or inputs.virtualLosses<0 or inputs.weight<0 or inputs.parentWeightPerVisit<=0:
        raise ValueError("invalid statistics")
    if any(not math.isfinite(getattr(inputs,n)) for n,t in Input._fields_) or any(not math.isfinite(getattr(params,n)) or getattr(params,n)<0 for n,t in Params._fields_):
        raise ValueError("invalid numeric inputs")
    out=C.c_double()
    if dll.kt_child_score(C.byref(params),C.byref(inputs),C.byref(out))!=0:raise RuntimeError("selection failed")
    return out.value

def from_snapshot(snapshot,edge_visits,**kw):
    return Input(visits=int(snapshot["visits"]),edgeVisits=edge_visits,weight=snapshot["weightSum"],
                 utility=snapshot["utilityAvg"],scoreMean=snapshot["scoreMeanAvg"],scoreMeanSq=snapshot["scoreMeanSqAvg"],**kw)
