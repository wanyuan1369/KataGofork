"""Independent behavioral checks of the experimental simultaneous boundary.
No imports of candidate tests. Does not certify equilibrium or full fidelity.
"""
import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from katatank.native_arena import NativeArena
from katatank.simultaneous_search import SimultaneousSearch
from katatank.nn_features import ACTIONS,ACTION_COUNT
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute,Direct

def initial(n):
    m=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
    a=NativeArena(m,[dict(x=300+i*150,y=300,angle=0) for i in range(n)],["assault"]*n,seed=77)
    for _ in range(15):a.advance([{}]*n)
    a.match.S.maxTick=64
    return a

def main():
    rows=[]
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        for n in (2,4,6):
            a=initial(n);before=a.native_state_bytes()
            def ev(x,flip=False):
                assert not x.terminal, "terminal must not call NN"
                p=np.zeros((n,ACTION_COUNT))
                for i in range(n):
                    p[i,7+i]=.8;p[i,36]=.2
                if flip:p[1,8]=.2;p[1,36]=.8
                return [Direct(.5,.5,0,0,0,0,0,0) for _ in range(n)],p
            first=[]
            for flip in (False,True):
                with GraphTable(g) as t,SimultaneousSearch(t,*libs,lambda x:ev(x,flip),b"independent",1) as s:
                    counts=s.run(a,1)
                    first.append(tuple(int(np.argmax(c)) for c in counts))
            assert first[0][0]==first[1][0] and first[0][1]!=first[1][1], "opponent pending action leaked into first selection"
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,ev,b"independent",1) as s:
                counts=s.run(a,9)
                reconstructed=np.zeros_like(counts)
                for joint,num in s.root_joint_visits.items():
                    for i,k in enumerate(joint):reconstructed[i,k]+=num
                assert np.array_equal(counts,reconstructed)
                assert np.all(counts.sum(1)==9)
                for joint,child in s.root.children.items():
                    b=a.clone();b.advance([dict(ACTIONS[k]) for k in joint])
                    assert b.terminal
                    assert b.native_state_bytes()==child.arena.native_state_bytes()
                    pts,_=b.scores()
                    for i in range(n):assert abs(child.direct[i].whiteWinProb-pts[i]/100)<1e-6
                assert a.native_state_bytes()==before
                rows.append(dict(mode=n,visits_per_seat=counts.sum(1).tolist(),joint_children=len(s.root.children),first_selection=list(first[0]),opponent_changed=list(first[1]),terminal_replay=True))
    print(json.dumps(rows))
if __name__=="__main__":main()
