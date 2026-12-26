"""Compile exact upstream exploration helpers, without copying/reimplementing formulas.
This is a component boundary, not full KataGo MCTS.
"""
import ctypes
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT/"cpp/search/searchexplorehelpers.cpp"
SOURCE_OID="e650110f411ff325e064ab428953e32578e3f016"

def build_puct(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    oid=subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(SOURCE)],text=True).strip()
    if oid!=SOURCE_OID:raise RuntimeError("upstream exploration source changed")
    # The exact source slice is compiled without modifying any function body.
    # Original lines 9-80 include cpuct helpers and selection/inverse methods.
    source=SOURCE.read_text().splitlines(keepends=True)
    segment="".join(source[8:80])
    if not segment.startswith("static double cpuctExploration(") or not segment.rstrip().endswith("}"):
        raise RuntimeError("upstream boundary mismatch")
    preamble=r'''
#include <cmath>
namespace KataTankPuct {
using std::sqrt;
using std::log;
// Narrow ABI fixture only; not a replacement for upstream Search/SearchParams.
struct SearchParams {
 double cpuctExploration,cpuctExplorationLog,cpuctExplorationBase;
 double humanSLCpuctExploration,humanSLCpuctPermanent;
};
enum Player { P_WHITE, P_BLACK };
struct Search {
 SearchParams searchParams;
 static constexpr double POLICY_ILLEGAL_SELECTION_VALUE = -1e50;
 double getExploreScaling(double,double) const;
 double getExploreScalingHuman(double) const;
 double getExploreSelectionValue(double,double,double,double,Player) const;
 double getExploreSelectionValueInverse(double,double,double,double,Player) const;
};
'''
    wrappers=r'''
}
extern "C" double kt_scale(double total,double stdev,double c,double clog,double base) {
 KataTankPuct::Search s{{c,clog,base,0,0}};
 return s.getExploreScaling(total,stdev);
}
extern "C" double kt_select(double scale,double policy,double weight,double utility,int white) {
 KataTankPuct::Search s{};
 return s.getExploreSelectionValue(scale,policy,weight,utility,
   white?KataTankPuct::P_WHITE:KataTankPuct::P_BLACK);
}
extern "C" double kt_inverse(double value,double scale,double policy,double utility,int white) {
 KataTankPuct::Search s{};
 return s.getExploreSelectionValueInverse(value,scale,policy,utility,
   white?KataTankPuct::P_WHITE:KataTankPuct::P_BLACK);
}
'''
    cpp=directory/"upstream_puct.cpp";cpp.write_text(preamble+segment+wrappers)
    lib=directory/"libupstream_puct.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC",str(cpp),"-o",str(lib)],check=True)
    dll=ctypes.CDLL(str(lib));D=ctypes.c_double;I=ctypes.c_int
    dll.kt_scale.argtypes=[D]*5;dll.kt_scale.restype=D
    for fn in (dll.kt_select,dll.kt_inverse):fn.argtypes=[D,D,D,D,I];fn.restype=D
    return dll

def select_for_player(dll,scale,policy,weight,utilities,seat):
    """Game-facing perspective adapter. Multiplayer utility vector is supplied,
    not invented or inferred from a white/black zero-sum assumption.
    """
    if len(utilities) not in (2,4,6) or not 0<=seat<len(utilities):
        raise ValueError("player utilities/seat")
    return dll.kt_select(scale,policy,weight,utilities[seat],1)
