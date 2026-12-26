"""Independent window/shuffle oracle and real-search ingestion probes."""
import sys,tempfile,json
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.native_arena import NativeArena
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save
from katatank.training_window import upstream,select_window,GameSource,VerifiedWindow,verify_game
from katatank.td_targets import build_td,targets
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
def reject(fn):
    try:fn()
    except ValueError:return True
    return False
def main():
    rng=np.random.default_rng(190)
    for i in range(300):
        counts=rng.integers(1,80,size=int(rng.integers(2,20))).tolist()
        total=sum(counts);low=int(rng.integers(1,total+1));high=int(rng.integers(low,total+1))
        exp=float(rng.choice([.5,.75,1.]));scale=low
        wanted=max(low,min(high,int(((total**exp-low**exp)/(exp*low**(exp-1)))+low)))
        order=[];used=0
        for idx in reversed(range(len(counts))):
            order.append(idx);used+=counts[idx]
            if used>=wanted:break
        assert select_window(counts,low,high,exp,1.,scale)==(order,wanted,used)
        n=total;seed=i
        refs=np.arange(n);labels=refs*3+1
        expected=np.random.RandomState(seed).permutation(n)[:low]
        x,y=upstream(seed)["joint_shuffle_take_first_n"](low,[refs,labels])
        np.testing.assert_array_equal(x,expected);np.testing.assert_array_equal(y,x*3+1)
    torch.manual_seed(432);torch.set_num_threads(2)
    e=NetworkEvaluator(build_model("b2c16"))
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        @contextmanager
        def search():
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
        sources=[];games=[]
        for n in (2,4,6):
            a=initial(n);data=collect_search_game(a,e,search,3,n)
            p=Path(d)/f"game{n}.npz";save(p,data,a,e.fingerprint)
            sources.append(GameSource(p,a,e,search));games.append(data)
        bad={**data,"root_values":data["root_values"].copy()}
        old=bad["root_values"][0,0,0];bad["root_values"][0,0,0]=.31 if old!=.31 else -.31
        p=Path(d)/"fake.npz";save(p,bad,a,e.fingerprint)
        assert reject(lambda:verify_game(GameSource(p,a,e,search)))
        td=build_td(d)
        assert reject(lambda:VerifiedWindow([sources[0],sources[0]],td,seed=1,min_rows=1))
        assert reject(lambda:VerifiedWindow(sources[:1],td,seed=1,min_rows=1,max_memory_bytes=1))
        w=VerifiedWindow(sources,td,seed=21,min_rows=1)
        expected=np.concatenate([np.column_stack((np.full(len(games[i]["seat"]),i),np.arange(len(games[i]["seat"])))) for i in (2,1,0)])
        expected=expected[np.random.RandomState(21).permutation(len(expected))]
        np.testing.assert_array_equal(w._refs,expected)
        target_list=[targets(td,g,361) for g in games]
        class Spy:
            batch_size=4
            cursor=0
            def step(self,data,td,rows):
                for j,(game,row) in enumerate(expected[self.cursor:self.cursor+4]):
                    g=games[game]
                    assert data["row_terminal_points"][j]==g["terminal_points"][g["seat"][row]]
                    np.testing.assert_array_equal(data["search_visits"][j],g["search_visits"][row])
                    np.testing.assert_array_equal(data["spatial"][j],g["spatial"][row])
                    np.testing.assert_array_equal(td[j],target_list[game][row])
                self.cursor+=4
                return self.cursor
        spy=Spy()
        while w.cursor<w.kept:w.train_next(spy)
        assert spy.cursor==24
    print(json.dumps(dict(window_reference_cases=300,shuffle_reference_cases=300,real_search_rows=24,forged_root_rejected=True,duplicate_rejected=True,memory_limit_rejected=True,batch_alignment=True)))
if __name__=="__main__":main()
