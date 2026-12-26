"""Independent original gatekeeper inequality and seat ownership/terminal oracle."""
import sys,json,tempfile,itertools
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.gatekeeper import gate_decision,evaluate_pairs,upstream_defaults
from katatank.native_arena import NativeArena
from katatank.nn_model import build_model
from katatank.nn_features import ACTIONS
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
import hashlib
def main():
    assert upstream_defaults()==dict(games=200,visits=150,search_threads=1,threshold=.5,draw=.5)
    checks=0
    for n in (2,4,6):
        for points in itertools.product((0.,.5,1.),repeat=n):
            for threshold in (.25,.5,.75,1.):
                r=gate_decision(points,threshold)
                assert r["candidate_points"]==sum(points)
                assert r["baseline_points"]==n-sum(points)
                assert r["accepted_by_score"]==(sum(points)+1e-10>=threshold*n)
                checks+=1
    torch.manual_seed(190);torch.set_num_threads(2)
    c=NetworkEvaluator(build_model("b2c16"));b=NetworkEvaluator(build_model("b2c16"))
    m=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
    a=NativeArena(m,[dict(x=300+i*150,y=300,angle=0) for i in range(2)],["assault"]*2,seed=77)
    a.match.S.maxTick=8
    trace=[]
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        @contextmanager
        def factory(e):
            trace.append(e.fingerprint)
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
        out=evaluate_pairs([("independent",a)],c,b,factory,playouts=2)
        assert trace==[c.fingerprint,b.fingerprint]*2+[b.fingerprint,c.fingerprint]*2
        for r in out["results"]:
            x=a.clone()
            for joint in r["joint_replay"]:x.advance([dict(ACTIONS[k]) if k>=0 else {} for k in joint])
            raw,changes=x.native_state_bytes()
            assert x.terminal and x.scores()[0][r["seat"]]/100==r["points"]
            assert hashlib.sha256(raw+bytes(changes)).hexdigest()==r["terminal_hash"]
        assert out["promotion"]=="NOT_AUTHORIZED"
        @contextmanager
        def wrong(e):
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,b,b.fingerprint.encode(),1) as s:yield s
        try:evaluate_pairs([("independent",a)],c,b,wrong,playouts=2)
        except ValueError as ex:assert "wrong model" in str(ex)
        else:raise AssertionError("wrong model accepted")
    print(json.dumps(dict(gate_reference_cases=checks,actual_paired_games=2,seat_model_order_verified=True,wrong_model_rejected=True)))
if __name__=="__main__":main()
