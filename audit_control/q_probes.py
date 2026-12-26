"""Independent Q loss, gradients and actual leaf-return aggregation."""
import sys,json,tempfile
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.nn_model import build_model,Q_CONFIGS
from katatank.nn_features import ACTION_COUNT
from katatank.q_targets import winloss_loss
from katatank.native_arena import NativeArena
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.search_data import save,validate
from katatank.training_window import GameSource,verify_game
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
def reject(fn):
    try:fn()
    except ValueError:return True
    return False
def main():
    torch.manual_seed(181);torch.set_num_threads(2)
    model=build_model(Q_CONFIGS[0])
    from katago.train.metrics_pytorch import Metrics
    m=Metrics(1,model);m.policy_len=ACTION_COUNT
    rng=np.random.default_rng(212)
    n=300;shape=(n,ACTION_COUNT)
    logits=rng.normal(size=(n,8,ACTION_COUNT));legal=rng.random(shape)>.3
    visits=rng.integers(0,11,size=shape)*legal
    visits[0]=0
    q=rng.uniform(-1,1,size=shape)*(visits>0)
    w=rng.uniform(.1,1,size=n)
    inp=torch.tensor(logits,requires_grad=True,dtype=torch.float64)
    out=winloss_loss(m,inp.masked_fill(~torch.tensor(legal)[:,None,:],-torch.inf),torch.tensor(q),torch.tensor(visits),torch.tensor(legal),torch.tensor(w))
    v=np.sqrt(visits);z=2*logits[:,6,:];p=(q+1)/2
    expected=1.5*w*((np.logaddexp(0,z)-p*z)*v).sum(1)/(v.sum(1)+1)
    np.testing.assert_allclose(out.detach().numpy(),expected,rtol=1e-10,atol=1e-10)
    out.sum().backward()
    grad=3*w[:,None]*(1/(1+np.exp(-z))-p)*v/(v.sum(1)[:,None]+1)
    np.testing.assert_allclose(inp.grad[:,6,:].numpy(),grad,rtol=1e-10,atol=1e-10)
    assert torch.count_nonzero(inp.grad[:,:6])==0 and torch.count_nonzero(inp.grad[:,7])==0
    e=NetworkEvaluator(model);rows=[]
    class LoggedSearch(SimultaneousSearch):
        def _backup(self,node,chosen,leaf):
            if node is self.root:
                for i,k in enumerate(chosen):
                    if k>=0:self.events[i][k].append(leaf[i].whiteWinProb-leaf[i].whiteLossProb)
            return super()._backup(node,chosen,leaf)
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        for seats in (2,4,6):
            traces=[]
            @contextmanager
            def search():
                with GraphTable(g) as t,LoggedSearch(t,*libs,e,e.fingerprint.encode(),2) as s:
                    s.events=[[[] for _ in range(ACTION_COUNT)] for _ in range(seats)]
                    yield s
                    traces.append(s.events)
            mp=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
            a=NativeArena(mp,[dict(x=300+i*150,y=300,angle=0) for i in range(seats)],["assault"]*seats,seed=77)
            a.match.S.maxTick=8
            data=collect_search_game(a,e,search,5,42)
            for idx,(tick,seat) in enumerate(zip(data["tick"],data["seat"])):
                events=traces[int(tick)//4][int(seat)]
                np.testing.assert_array_equal(data["search_visits"][idx],[len(x) for x in events])
                np.testing.assert_allclose(data["search_q_wl"][idx],[np.mean(x) if x else 0 for x in events],rtol=1e-6,atol=1e-7)
            pos=tuple(np.argwhere(data["search_visits"]>0)[0])
            bad={**data,"search_q_wl":data["search_q_wl"].copy()};bad["search_q_wl"][pos]=1.1
            assert reject(lambda:validate(bad,a,e.fingerprint))
            bad["search_q_wl"][pos]=.42 if data["search_q_wl"][pos]!=.42 else -.42
            path=Path(d)/f"bad{seats}.npz";save(path,bad,a,e.fingerprint)
            assert reject(lambda:verify_game(GameSource(path,a,e,search)))
            rows.append(dict(mode=seats,rows=len(data["seat"]),actual_leaf_targets_match=True,forged_q_rejected=True))
    print(json.dumps(dict(q_loss_reference_rows=n,gradient_elements=n*ACTION_COUNT,score_gradient_zero=True,actual_search=rows)))
if __name__=="__main__":main()
