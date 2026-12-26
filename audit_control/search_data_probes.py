"""Independent data replay and tamper probes, without candidate tests."""
import sys,tempfile,json
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.native_arena import NativeArena
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save,read
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute

def initial(n):
    m=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
    a=NativeArena(m,[dict(x=300+i*150,y=300,angle=0) for i in range(n)],["assault"]*n,seed=77)
    a.match.S.maxTick=8
    return a

def main():
    torch.manual_seed(321);torch.set_num_threads(2)
    e=NetworkEvaluator(build_model("b2c16"));results=[]
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        @contextmanager
        def search():
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
        for n in (2,4,6):
            a=initial(n);data=collect_search_game(a,e,search,3,42)
            good=Path(d)/f"good{n}.npz";bad=Path(d)/f"bad{n}.npz"
            save(good,data,a,e.fingerprint);x=read(good,a,e.fingerprint)
            assert np.all(x["search_visits"].sum(1)==3)
            rejected=0
            for key in ("spatial","global_input","search_visits","root_joint_counts","terminal_points","chosen","root_joint_offsets","joint_replay","root_values","initial_state_sha256"):
                z={k:np.array(v,copy=True) for k,v in x.items()}
                if key=="initial_state_sha256":z[key]=np.array("0"*64)
                elif key=="root_values":z[key].flat[0]=2
                else:z[key].flat[0]+=1
                np.savez_compressed(bad,**z)
                try:read(bad,a,e.fingerprint)
                except ValueError:rejected+=1
                else:raise AssertionError("accepted tampering: "+key)
            results.append(dict(mode=n,rows=len(x["seat"]),tamper_rejections=rejected,terminal_replay=True))
    print(json.dumps(dict(replay_probes=results)))
if __name__=="__main__":main()
