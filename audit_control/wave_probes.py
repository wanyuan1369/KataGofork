"""Independent wave concurrency checks: actual overlapping workers, real NN, abort."""
import sys,json,tempfile,threading
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.native_arena import NativeArena
from katatank.nn_model import build_model
from katatank.nn_features import ACTION_COUNT,encode,ACTIONS
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch
from katatank.wave_search import WaveSearch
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
    return a
def main():
    torch.manual_seed(812);torch.set_num_threads(1)
    e=NetworkEvaluator(build_model("b2c16"));rows=[]
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        a=initial(2)
        for fail in (False,True):
            barrier=threading.Barrier(2);threads=set();lock=threading.Lock()
            def fixture(x):
                if x.tick>a.tick:
                    with lock:threads.add(threading.get_ident())
                    barrier.wait(timeout=10)
                    if fail:raise RuntimeError("independent fault")
                p=np.zeros((x.n,ACTION_COUNT))
                for i in range(x.n):p[i,np.flatnonzero(encode(x,i)[2])[:2]]=.5
                return [Direct(.5,.5,0,0,0,0,0,0) for _ in range(x.n)],p
            with GraphTable(g) as t,WaveSearch(t,*libs,fixture,b"independent-overlap",1) as s:
                try:c=s.run_parallel(a,2,2)
                except RuntimeError as ex:
                    assert fail and str(ex)=="independent fault",str(ex)
                    assert s.completed==0 and not s.root_joint_visits
                else:
                    assert not fail and len(s.root_joint_visits)==2
                    assert s.completed==2
                assert len(threads)==2 and not s.inflight
        for n in (2,4,6):
            a=initial(n);before=a.native_state_bytes();out=[]
            for _ in range(2):
                with GraphTable(g) as t,WaveSearch(t,*libs,e,e.fingerprint.encode(),2) as s:
                    c=s.run_parallel(a,7,3)
                    assert s.completed==7 and not s.inflight
                    rebuilt=np.zeros_like(c)
                    for joint,num in s.root_joint_visits.items():
                        for i,k in enumerate(joint):
                            assert k>=0 and encode(a,i)[2][k]
                            rebuilt[i,k]+=num
                    np.testing.assert_array_equal(c,rebuilt)
                    np.testing.assert_array_equal(c.sum(1),np.full(n,7))
                    for i in range(n):assert s.root.stats[i]["visits"]==8
                    out.append((c.copy(),dict(s.root_joint_visits),s.root.stats))
            np.testing.assert_array_equal(out[0][0],out[1][0])
            assert out[0][1:]==out[1][1:]
            assert a.native_state_bytes()==before
            rows.append(dict(mode=n,actual_network_playouts=7,repeat_equal=True))
    print(json.dumps(dict(overlapping_threads=2,aborted_wave_clean=True,real_network_waves=rows)))
if __name__=="__main__":main()
