"""Independent real V17 resume and upstream EMA numerical reference."""
import sys,json,tempfile
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.native_arena import NativeArena
from katatank.nn_model import build_model
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.td_targets import build_td,targets
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
from katatank.synchronous_training import upstream_defaults
def reject(fn):
    try:fn()
    except (ValueError,RuntimeError,KeyError):return True
    return False
def main():
    torch.manual_seed(821);torch.set_num_threads(2)
    name="b7c96h3tfrs-fson-silu";m=build_model(name);e=NetworkEvaluator(m)
    assert upstream_defaults()==dict(NUM_GAMES_PER_CYCLE=500,NUM_THREADS_FOR_SHUFFLING=8,NUM_TRAIN_SAMPLES_PER_EPOCH=100000,MAX_TRAIN_PER_DATA=8,NUM_TRAIN_SAMPLES_PER_SWA=80000,BATCHSIZE=128,SHUFFLE_MINROWS=100000,MAX_TRAIN_SAMPLES_PER_CYCLE=500000,TAPER_WINDOW_SCALE=50000,SHUFFLE_KEEPROWS=600000)
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        @contextmanager
        def search():
            with GraphTable(g) as table,SimultaneousSearch(table,*libs,e,e.fingerprint.encode(),1) as s:yield s
        mp=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
        a=NativeArena(mp,[dict(x=300+i*150,y=300,angle=0) for i in range(2)],["assault"]*2,seed=77);a.match.S.maxTick=8
        data=collect_search_game(a,e,search,2,8);td=targets(build_td(d),data,361)
        t=TrainerStep(m,2,swa_period=12)
        for j in range(6):
            t.step(data,td,np.array([j%2*2,j%2*2+1]))
            assert int(t.swa_model.n_averaged)==int(j==5)
        first={k:p.detach().clone() for k,p in t.model.named_parameters()}
        for k,p in t.swa_model.module.named_parameters():torch.testing.assert_close(p,first[k],atol=0,rtol=0)
        path=Path(d)/"model.ckpt";save_checkpoint(t,path,name,allow_v17=True)
        u=load_checkpoint(path,expected_config=name,expected_batch=2,allow_v17=True)
        assert t.state==u.state and t.running==u.running
        for j in range(6):
            rows=np.array([j%2*2,j%2*2+1])
            assert t.step(data,td,rows)==u.step(data,td,rows)
        assert t.state==u.state and t.running==u.running and int(t.swa_model.n_averaged)==int(u.swa_model.n_averaged)==2
        active=[];inactive=[]
        for (k,p),(k2,q) in zip(t.model.named_parameters(),u.model.named_parameters()):
            assert k==k2;torch.testing.assert_close(p,q,atol=0,rtol=0)
            # SGD lazily initializes state only on gradients. Compare presence,
            # keys and every tensor, not just buffers that happen to exist.
            x=t.optimizer.state.get(p,{});y=u.optimizer.state.get(q,{})
            assert (p in t.optimizer.state)==(q in u.optimizer.state),k
            assert set(x)==set(y),k
            assert set(x)<= {"momentum_buffer"},k
            if "momentum_buffer" in x:
                torch.testing.assert_close(x["momentum_buffer"],y["momentum_buffer"],atol=0,rtol=0)
                active.append(k)
            else:
                assert p.grad is None and q.grad is None,k
                inactive.append(k)
        assert active and inactive
        assert "conv_spatial.weight" in active and "policy_head.conv2p.weight" in active and "value_head.linear_valuehead.weight" in active
        print(json.dumps(dict(momentum_tensors=len(active),untrained_parameters=inactive)))
        raw=dict(t.model.named_parameters());other=dict(u.swa_model.module.named_parameters())
        for k,p in t.swa_model.module.named_parameters():
            torch.testing.assert_close(p,first[k]+.125*(raw[k]-first[k]),atol=0,rtol=0)
            torch.testing.assert_close(p,other[k],atol=0,rtol=0)
        for k in ("baseline","running","missing_swa","swa_weights"):
            ck=torch.load(path,map_location="cpu",weights_only=True)
            if k=="baseline":ck["train_state"]["modelnorm_normal_baseline"]=0
            elif k=="running":ck["running_metrics"]["weights"]["norm_normal_batch"]=-1
            elif k=="missing_swa":del ck["swa_model"]
            else:next(v for v in ck["swa_model"].values() if v.is_floating_point()).flatten()[0]+=1
            bad=Path(d)/"bad.ckpt";torch.save(ck,bad)
            assert reject(lambda:load_checkpoint(bad,allow_v17=True)),k
    print(json.dumps(dict(original_loop_defaults=10,real_v17_resume_steps=6,ema_reference_snapshots=2,adaptive_and_momentum_match=True,corruptions_rejected=4)))
if __name__=="__main__":main()
