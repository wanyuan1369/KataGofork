"""Compile original KataGo FPU body unchanged against a minimal component ABI.
This is not the complete Search or NN evaluator.
"""
import ctypes as C
import subprocess
from pathlib import Path
from katatank.puct_bridge import ROOT,SOURCE,SOURCE_OID

class Params(C.Structure):
    _fields_=[(n,C.c_double) for n in (
        "cpuctUtilityStdevPrior","cpuctUtilityStdevPriorWeight","cpuctUtilityStdevScale",
        "fpuParentWeightByVisitedPolicyPow","fpuParentWeight","rootFpuReductionMax",
        "fpuReductionMax","rootFpuLossProp","fpuLossProp","winLossUtilityFactor",
        "staticScoreUtilityFactor","dynamicScoreUtilityFactor")]+[("fpuParentWeightByVisitedPolicy",C.c_int)]

def build_fpu(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(SOURCE)],text=True).strip()!=SOURCE_OID:
        raise RuntimeError("official source mismatch")
    lines=SOURCE.read_text().splitlines(keepends=True)
    segment="".join(lines[264:321])
    if not segment.startswith("double Search::getFpuValueForChildrenAssumeVisited(") or not segment.rstrip().endswith("}"):
        raise RuntimeError("FPU source boundary mismatch")
    header=r'''
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
namespace KTFpu {
using std::sqrt;
using std::pow;
enum Player { P_WHITE, P_BLACK };
struct SearchParams {
 double cpuctUtilityStdevPrior,cpuctUtilityStdevPriorWeight,cpuctUtilityStdevScale;
 double fpuParentWeightByVisitedPolicyPow,fpuParentWeight,rootFpuReductionMax;
 double fpuReductionMax,rootFpuLossProp,fpuLossProp,winLossUtilityFactor;
 double staticScoreUtilityFactor,dynamicScoreUtilityFactor;
 int fpuParentWeightByVisitedPolicy;
};
struct Stats {
 std::atomic<int64_t> visits;
 std::atomic<double> weightSum,utilityAvg,utilitySqAvg;
};
struct SearchNode {
 Stats stats;
 double nnUtility;
 const double* getNNOutput() const {return &nnUtility;}
};
struct Search {
 SearchParams searchParams;
 double getUtilityFromNN(double alreadyEvaluatedUtility) const {return alreadyEvaluatedUtility;}
 double getFpuValueForChildrenAssumeVisited(const SearchNode&,Player,bool,double,double&,double&,double&) const;
};
'''
    wrapper=r'''
}
extern "C" double kt_fpu(const KTFpu::SearchParams* params, int64_t visits,
 double weight,double utility,double utilitySq,double nnUtility,int white,int root,double mass,double* out) {
 KTFpu::Search s{*params};
 KTFpu::SearchNode n{{visits,weight,utility,utilitySq},nnUtility};
 return s.getFpuValueForChildrenAssumeVisited(n,white?KTFpu::P_WHITE:KTFpu::P_BLACK,root!=0,mass,out[0],out[1],out[2]);
}
'''
    cpp=directory/"upstream_fpu.cpp";cpp.write_text(header+segment+wrapper)
    lib=directory/"libupstream_fpu.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC",str(cpp),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));D=C.c_double
    dll.kt_fpu.argtypes=[C.POINTER(Params),C.c_int64,D,D,D,D,C.c_int,C.c_int,D,C.POINTER(D)]
    dll.kt_fpu.restype=D
    return dll

def evaluate(dll,params,visits,weight,utility,utility_sq,nn_utility,white,root,mass):
    # Guard invalid external inputs before entering the upstream asserted preconditions.
    if visits<=0 or weight<=0 or not 0<=mass<=1 or params.cpuctUtilityStdevPrior<=0 or params.cpuctUtilityStdevPriorWeight<=0:
        raise ValueError("invalid FPU input")
    out=(C.c_double*3)()
    value=dll.kt_fpu(C.byref(params),visits,weight,utility,utility_sq,nn_utility,white,root,mass,out)
    return (value,*out)
