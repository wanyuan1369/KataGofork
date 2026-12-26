"""Generate a native component from exact pinned upstream statistics source.
No substitute MCTS. Utility is an explicit precomputed input; upstream
result/score utility, subtree bias and pattern bonus are not yet wired.
"""
import ctypes as C
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SOURCES={
    "cpp/search/searchnode.h":"cedbae37d40246585a35a83a08fe47d6185fee25",
    "cpp/search/searchnode.cpp":"d9a40ae7b8e84353fd8ede57685eeb3e34b97828",
    "cpp/search/searchupdatehelpers.cpp":"b4bca95c20cf1930d7a3845715ce3896b8795645",
}

def exact_slice(path,start,end,first,last):
    file=ROOT/path
    oid=subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(file)],text=True).strip()
    if oid!=SOURCES[path]:raise RuntimeError("official blob changed: "+path)
    result="".join(file.read_text().splitlines(keepends=True)[start-1:end])
    if not result.startswith(first) or not result.rstrip().endswith(last):
        raise RuntimeError("official slice boundary changed: "+path)
    return result

def generate(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    declarations=exact_slice("cpp/search/searchnode.h",17,90,"struct NodeStatsAtomic {","}")
    definitions=exact_slice("cpp/search/searchnode.cpp",8,60,"NodeStatsAtomic::NodeStatsAtomic()","{}")
    update=exact_slice("cpp/search/searchupdatehelpers.cpp",40,80,"  double utilitySq = utility * utility;","}")
    header=directory/"upstream_tank_stats.hpp"
    header.write_text("#pragma once\n#include <algorithm>\n#include <atomic>\n#include <cstdint>\nnamespace KataTankStats {\n"+declarations+definitions+r'''
struct LeafNode {
 NodeStatsAtomic stats;
 std::atomic_flag statsLock = ATOMIC_FLAG_INIT;
};
struct WarningSink {
 unsigned warnings=0;
 void write(const char*) {++warnings;}
};
// This boundary starts AFTER upstream computes utility; it retains the
// exact locked statistics block, not the preceding game-dependent utility.
inline unsigned addPrecomputedLeafValue(LeafNode& node,
 double winLossValue,double noResultValue,double scoreMean,double scoreMeanSq,
 double lead,double weight,double utility,bool assumeNoExistingWeight) {
 WarningSink sink;
 WarningSink* logger=&sink;
'''+update+r'''
 return sink.warnings;
}
} // namespace KataTankStats
''')
    return header

FIELDS=("visits","winLossValueAvg","noResultValueAvg","scoreMeanAvg","scoreMeanSqAvg","leadAvg","utilityAvg","utilitySqAvg","weightSum","weightSqSum","childWeight","childWeightSq")

def build_node_stats(directory):
    header=generate(directory)
    lib=header.parent/"libkt_node_stats.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC",
        "-I",str(header.parent),str(ROOT/"katatank/cpp/node_stats_bridge.cpp"),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));P=C.c_void_p;I=C.c_int;D=C.c_double
    dll.kt_stats_create.argtypes=[I];dll.kt_stats_create.restype=P
    dll.kt_stats_delete.argtypes=[P];dll.kt_stats_delete.restype=None
    dll.kt_stats_append.argtypes=[P,I,C.POINTER(D),D];dll.kt_stats_append.restype=I
    dll.kt_stats_snapshot.argtypes=[P,I,C.c_int64,C.POINTER(D)];dll.kt_stats_snapshot.restype=I
    return dll

class PlayerStats:
    """One original stats accumulator per seat, not a shared multiplayer utility assumption."""
    def __init__(self,dll,n):
        self.dll=dll;self.n=n;self.handle=dll.kt_stats_create(n)
        if not self.handle:raise ValueError("invalid seat count")
    def close(self):
        if self.handle:self.dll.kt_stats_delete(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def append(self,values,weight):
        if not self.handle or len(values)!=self.n or any(len(v)!=6 for v in values):
            raise ValueError("expected six numeric values per seat")
        a=(C.c_double*(6*self.n))(*(v for row in values for v in row))
        if self.dll.kt_stats_append(self.handle,self.n,a,weight)!=0:raise ValueError("invalid leaf input")
    def snapshot(self,seat,edge_visits):
        if not self.handle:raise ValueError("closed")
        out=(C.c_double*len(FIELDS))()
        if self.dll.kt_stats_snapshot(self.handle,seat,edge_visits,out)!=0:raise ValueError("invalid snapshot")
        return dict(zip(FIELDS,out))
