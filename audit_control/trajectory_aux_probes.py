"""Independent target provenance on native replay and original loss oracle."""
import sys,json,tempfile
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.native_arena import NativeArena
from katatank.nn_model import build_model,forward
from katatank.nn_features import ACTION_COUNT,ACTIONS,POS_LEN,encode
from katatank.simultaneous_search import NetworkEvaluator,SimultaneousSearch,collect_search_game
from katatank.trajectory_targets import derive,trajectory_losses
from katatank.graph_bridge import build_graph,GraphTable
from katatank.node_stats_bridge import build_node_stats
from katatank.puct_bridge import build_puct
from katatank.fpu_bridge import build_fpu
from katatank.child_selection import build_selection
from katatank.recompute_bridge import build_recompute
def main():
    torch.manual_seed(394);torch.set_num_threads(2)
    m=build_model("b2c16");e=NetworkEvaluator(m)
    from katago.train.metrics_pytorch import Metrics
    metrics=Metrics(1,m);metrics.policy_len=ACTION_COUNT
    checked=[]
    with tempfile.TemporaryDirectory() as d:
        g=build_graph(d);libs=(build_node_stats(d),build_puct(d),build_fpu(d),build_selection(d),build_recompute(d))
        @contextmanager
        def search():
            with GraphTable(g) as t,SimultaneousSearch(t,*libs,e,e.fingerprint.encode(),1) as s:yield s
        for n in (2,4,6):
            mp=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
            initial=NativeArena(mp,[dict(x=300+i*150,y=300,angle=0) for i in range(n)],["assault"]*n,seed=77)
            initial.match.S.maxTick=140 if n==2 else 12
            data=collect_search_game(initial,e,search,2,78+n)
            labels=derive(data,initial)
            a=initial.clone();frames=[]
            for joint in data["joint_replay"]:
                frames.append([encode(a,i)[0][4].copy() for i in range(n)])
                a.advance([dict(ACTIONS[k]) if k>=0 else {} for k in joint])
            frames.append([encode(a,i)[0][4].copy() for i in range(n)])
            for j,(tick,seat) in enumerate(zip(data["tick"],data["seat"])):
                other=np.where((data["tick"]==tick)&(data["seat"]!=seat))[0]
                expected=sum(data["search_visits"][k]/data["search_visits"][k].sum() for k in other)/len(other)
                np.testing.assert_allclose(labels["opponent_policy"][j],expected,atol=1e-7)
                np.testing.assert_array_equal(labels["opponent_legal"][j],np.logical_or.reduce(data["legal"][other]))
                for k,h in enumerate((8,32)):
                    frame=frames[min(int(tick)//4+h,len(frames)-1)]
                    np.testing.assert_array_equal(labels["future_position"][j,k],frame[seat]-np.maximum.reduce([v for i,v in enumerate(frame) if i!=seat]))
                seq=[float(data["root_values"][int(t)//4,seat,0]) for t in data["tick"][(data["seat"]==seat)&(data["tick"]>=tick)]]
                seq.append(2*float(data["terminal_points"][seat])/100-1)
                expected=sum((i+1)*(b-a)**2 for i,(a,b) in enumerate(zip(seq,seq[1:])))
                np.testing.assert_allclose(labels["variance_time"][j],expected,rtol=1e-6,atol=1e-7)
            rows=np.arange(min(4,len(data["seat"])))
            sp,glob,legal,cell,prep=[torch.from_numpy(data[k][rows]) for k in ("spatial","global_input","legal","cell","prep")]
            _,_,raw=forward(m,sp,glob,legal,cell,prep);post=m.postprocess_output(raw)[0]
            w=torch.ones(len(rows));loss=trajectory_losses(metrics,m,raw,sp,cell,prep,labels,rows,w)
            p=raw[0][0].detach().numpy().reshape(len(rows),6,ACTION_COUNT,-1)
            ix=np.where(prep.numpy(),POS_LEN*POS_LEN,cell.numpy())
            logits=np.stack([p[j,:,:,ix[j]] for j in range(len(rows))])
            target=labels["opponent_policy"][rows];mask=labels["opponent_legal"][rows]
            soft=((target+1e-7)*mask)**.25;soft/=soft.sum(1,keepdims=True)
            def ce(head,dist):
                z=np.where(mask,logits[:,head],-5000.)
                return .15*(-dist*(z-np.logaddexp.reduce(z,axis=1,keepdims=True))).sum()
            future=labels["future_position"][rows];board=sp[:,0].numpy()
            value=(np.tanh(post[6].detach().numpy())-future)**2*board[:,None]*np.array([1.,.25])[None,:,None,None]
            pos=.25*(value.sum((1,2,3))/np.sqrt(board.sum((1,2)))).sum()
            diff=post[11].detach().numpy()-labels["variance_time"][rows]-1e-5
            var=.0003*np.where(np.abs(diff)>50,50*np.abs(diff)-1250,.5*diff**2).sum()
            np.testing.assert_allclose([float(x.detach()) for x in loss],[ce(1,target),8*ce(3,soft),pos,var],rtol=2e-5,atol=2e-6)
            m.zero_grad(set_to_none=True);sum(loss).backward()
            assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            grad=m.policy_head.linear_pass2.weight.grad.reshape(6,-1)
            assert grad[1].abs().sum()>0 and grad[3].abs().sum()>0 and grad[[0,2,4,5]].abs().sum()==0
            assert all(p.grad is not None for p in m.value_head.conv_futurepos.parameters())
            checked.append(dict(mode=n,rows=len(data["seat"]),steps=len(frames)-1,all_targets_and_losses_match=True))
    print(json.dumps(dict(trajectory_reference=checked,original_loss_oracle=True,actual_terminal_frame=True)))
if __name__=="__main__":main()
