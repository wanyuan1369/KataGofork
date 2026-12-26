"""Independent prior-checkpoint vs persistent real search and native backup oracle."""
import sys,json,tempfile
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
def snapshot():
    from katatank.native_arena import NativeArena
    from katatank.simultaneous_search import SimultaneousSearch
    from katatank.nn_features import ACTION_COUNT,encode
    from katatank.graph_bridge import build_graph,GraphTable
    from katatank.node_stats_bridge import build_node_stats
    from katatank.puct_bridge import build_puct
    from katatank.fpu_bridge import build_fpu
    from katatank.child_selection import build_selection
    from katatank.recompute_bridge import build_recompute,Direct
    results=[]
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        for n in (2,4,6):
            m=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
            a=NativeArena(m,[dict(x=300+i*150,y=300,angle=0) for i in range(n)],["assault"]*n,seed=77)
            for _ in range(15):a.advance([{}]*n)
            a.match.S.maxTick=72
            def ev(x):
                p=np.zeros((n,ACTION_COUNT));v=[]
                for i in range(n):
                    if x.match.S.tanks[i].alive:
                        legal=np.flatnonzero(encode(x,i)[2]);p[i,legal[:3]]=[.5,.3,.2]
                    w=.5+.2*np.sin(x.tick+i)
                    v.append(Direct(w,1-w,0,0,0,0,0,0))
                return v,p
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,ev,b"persistent-oracle",3) as s:
                c=s.run(a,18)
                results.append(dict(mode=n,visits=c.tolist(),stats=s.root.stats,trace=[[list(k),v] for k,v in sorted(s.root_joint_visits.items())]))
    print(json.dumps(results,sort_keys=True))
def compare(a,b):
    x=json.loads(Path(a).read_text());y=json.loads(Path(b).read_text())
    assert len(x)==len(y)==3
    for p,q in zip(x,y):
        for k in ("mode","visits","trace"):assert p[k]==q[k],k
        for u,v in zip(p["stats"],q["stats"]):
            assert u.keys()==v.keys()
            np.testing.assert_allclose(list(u.values()),list(v.values()),rtol=1e-10,atol=1e-10)
    print(json.dumps(dict(real_search_modes=[2,4,6],playouts_per_mode=18,visits_trace_and_stats_match=True)))
if __name__=="__main__":
    if sys.argv[1]=="snapshot":snapshot()
    else:compare(*sys.argv[2:4])
