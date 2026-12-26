"""Independent disk row equivalence with raw verified replay and original permutation."""
import sys,json,tempfile,inspect
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.native_arena import NativeArena
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save
from katatank.training_window import GameSource
from katatank.disk_window import DiskStore
from katatank.trajectory_targets import derive
from katatank.td_targets import build_td,targets
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.trainer_step import TrainerStep
def main():
    assert inspect.signature(TrainerStep).parameters["optimistic"].default is False
    torch.manual_seed(613);torch.set_num_threads(2)
    m=build_model("b2c16");e=NetworkEvaluator(m)
    for profile in ({},{"auxiliary":True,"optimistic":True}):
        t=TrainerStep(m,2,**profile)
        assert t.optimistic==profile.get("optimistic",False)
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d));td=build_td(d)
        @contextmanager
        def factory():
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
        store=DiskStore(Path(d)/"rows",td,trajectory_auxiliary=True)
        arrays=[];sources=[]
        for n in (2,4,6):
            mp=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
            a=NativeArena(mp,[dict(x=300+i*150,y=300,angle=0) for i in range(n)],["assault"]*n,seed=77);a.match.S.maxTick=8
            data=collect_search_game(a,e,factory,2,n)
            path=Path(d)/f"game{n}.npz";save(path,data,a,e.fingerprint)
            source=GameSource(path,a,e,factory);sources.append(source)
            record=store.add(source)
            expect={k:data[k] for k in ("spatial","global_input","legal","cell","prep","search_visits","search_q_wl")}
            expect["row_terminal_points"]=np.asarray(data["terminal_points"][data["seat"]],np.float32)
            expect["td"]=targets(td,data,361)
            expect.update(derive(data,a));arrays.append(expect)
            raw=np.load(record.path,allow_pickle=False)
            for k,v in expect.items():np.testing.assert_array_equal(raw[k],v)
        refs=np.array([(i,j) for i in (2,1,0) for j in range(len(arrays[i]["td"]))],np.int64)
        count=0
        with patch("katatank.disk_window.verify_game",side_effect=AssertionError("old game search rerun")):
            for seed in (1,91,891):
                order=np.random.RandomState(seed).permutation(len(refs))
                expected=refs[order]
                w=store.window(seed=seed,min_rows=1)
                np.testing.assert_array_equal(w._refs,expected)
                class Capture:
                    batch_size=3;trajectory_auxiliary=True
                    def step(self,data,td,rows):
                        nonlocal count
                        selected=expected[w.cursor:w.cursor+3]
                        for k in arrays[0]:
                            truth=np.stack([arrays[i][k][j] for i,j in selected])
                            np.testing.assert_array_equal(td if k=="td" else data[k],truth)
                        count+=3
                        return {"ok":True}
                for _ in range(len(refs)//3):assert w.train_next(Capture())=={"ok":True}
            with open(store._records[-1].path,"r+b") as f:
                f.seek(-1,2);x=f.read(1);f.seek(-1,2);f.write(bytes([x[0]^1]))
            try:store.window(seed=1,min_rows=1)
            except ValueError:pass
            else:raise AssertionError("tampered cache accepted")
        for budget,kw in ((1,dict(max_memory_bytes=1)),(1,dict(max_disk_bytes=1))):
            tiny=DiskStore(Path(d)/("tiny"+str(len(list(Path(d).iterdir())))),td,**kw)
            try:tiny.add(sources[0])
            except ValueError:pass
            else:raise AssertionError("budget exceeded")
            assert not tiny._records and not list(tiny.root.iterdir())
    print(json.dumps(dict(disk_rows_checked=count,original_permutations=3,prior_search_reruns=0,tamper_rejected=True,budgets_rejected=2,constructor_profile_verified=True)))
if __name__=="__main__":main()
