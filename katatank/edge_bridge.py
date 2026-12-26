"""Exact original edge visit methods and graph catch-up function.
The caller supplies the RNG outcome at this boundary; no new random policy.
"""
import ctypes as C
from pathlib import Path
import subprocess
from katatank.node_stats_bridge import generate,exact_slice,ROOT

def build_edge(directory):
    d=Path(directory).resolve();generate(d)
    # Verify search.cpp independently; exact_slice uses the stats source list.
    path=ROOT/"cpp/search/search.cpp"
    oid=subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(path)],text=True).strip()
    if oid!="739bbe61fb2556fb71a5c77335f1c1cd664dc817":raise RuntimeError("original search changed")
    catchup="".join(path.read_text().splitlines(keepends=True)[1569:1607])
    if not catchup.startswith("bool Search::maybeCatchUpEdgeVisits(") or not catchup.rstrip().endswith("}"):
        raise RuntimeError("catch-up slice mismatch")
    decl=exact_slice("cpp/search/searchnode.h",109,142,"struct SearchChildPointer {","};")
    impl=exact_slice("cpp/search/searchnode.cpp",79,100,"SearchChildPointer::SearchChildPointer():","}")
    cpp=d/"upstream_edge.cpp"
    cpp.write_text(r'''
#include "upstream_tank_stats.hpp"
#include <array>
#include <cmath>
namespace KTEdge {
using KataTankStats::NodeStatsAtomic;
struct SearchNode;
using Loc=int;
struct Board {static constexpr Loc NULL_LOC=-1;};
'''+decl+r'''
using SearchNodeState=int;
struct SearchNodeChildrenReference {
 SearchChildPointer* ptr;
 SearchChildPointer& operator[](int i) const {return ptr[i];}
};
struct SearchNode {
 NodeStatsAtomic stats;
 std::array<SearchChildPointer,1> edges;
 SearchNodeChildrenReference getChildren(const SearchNodeState&) {return {edges.data()};}
};
struct RandFixture {
 bool outcome;
 bool nextBool(double) {return outcome;}
};
struct SearchThread {RandFixture rand;};
struct SearchParams {double graphSearchCatchUpLeakProb;};
struct Search {
 SearchParams searchParams;
 bool maybeCatchUpEdgeVisits(SearchThread&,SearchNode&,const SearchNode*,const SearchNodeState&,int);
};
'''+impl+catchup+r'''
}
extern "C" int kt_edge_catchup(int64_t childVisits,int64_t* edgeVisits,double leak,int outcome) {
 if(!edgeVisits || childVisits<0 || *edgeVisits<0 || !std::isfinite(leak) || leak<0 || leak>1) return -1;
 KTEdge::SearchNode parent,child;
 child.stats.visits.store(childVisits);
 parent.edges[0].setEdgeVisits(*edgeVisits);
 KTEdge::Search s{{leak}};
 KTEdge::SearchThread t{{outcome!=0}};
 bool caught=s.maybeCatchUpEdgeVisits(t,parent,&child,0,0);
 *edgeVisits=parent.edges[0].getEdgeVisits();
 return caught?1:0;
}
''')
    lib=d/"libkt_edge.so"
    subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra","-Werror","-shared","-fPIC",
                    "-I",str(d),str(cpp),"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib))
    dll.kt_edge_catchup.argtypes=[C.c_int64,C.POINTER(C.c_int64),C.c_double,C.c_int]
    dll.kt_edge_catchup.restype=C.c_int
    return dll

def catch_up(dll,child_visits,edge_visits,leak_probability,leak_draw):
    value=C.c_int64(edge_visits)
    result=dll.kt_edge_catchup(child_visits,C.byref(value),leak_probability,int(leak_draw))
    if result<0:raise ValueError("invalid catch-up inputs")
    return bool(result),value.value
