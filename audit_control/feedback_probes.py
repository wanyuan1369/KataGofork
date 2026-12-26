"""External to the candidate, CPU only. No candidate test fixtures or private data."""
from copy import deepcopy
import json,math,sys,tempfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()))
from katatank.checkpoint import save_checkpoint,load_checkpoint
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.native_arena import NativeArena
from katatank.nn_features import ACTION_COUNT,encode
from katatank.simultaneous_search import NetworkEvaluator

def optimizer_probe(name,tmp):
    model=build_model("b2c16")
    ref=deepcopy(model)
    t=TrainerStep(model,16,optimizer_name=name)
    # Reconstruct the V15 groups at the first warmup level independently of
    # the candidate's exec environment. Run the actual upstream class on ref.
    groups={}
    ref.add_reg_dict(groups)
    expected=[]
    for key,params in groups.items():
        if not params:continue
        eligible=key in {"normal","normal_attn","normal_gab","gab_mlp","tab_module"}
        scale=.5 if key in {"output","output_noreg"} else 2. if eligible and name=="Muon" else 1.
        wd=1e-8 if key in {"input_noreg","noreg","output_noreg"} else .005
        if eligible and key!="normal":wd*=.5
        expected.append(dict(group_name=key,params=params,use_muon=eligible,
            lr=1.33*3e-5/20*scale/.5*math.sqrt(16/256),weight_decay=wd*math.sqrt(16/256)))
    if name=="Muon":
        from muon.muon import SingleDeviceMuonWithAuxAdam
        opt=SingleDeviceMuonWithAuxAdam(expected,adjust_lr_fn="match_rms_adamw")
    else:opt=torch.optim.AdamW(expected,lr=1.)
    assert type(t.optimizer)==type(opt)
    for a,b in zip(t.optimizer.param_groups,opt.param_groups,strict=True):
        assert a["group_name"]==b["group_name"] and a["use_muon"]==b["use_muon"]
        for key in ("lr","weight_decay"):assert math.isclose(a[key],b[key],rel_tol=1e-13)
    slow=[p.detach().clone() for p in ref.parameters()]
    steps=0
    for j in range(12):
        for p,q in zip(model.parameters(),ref.parameters(),strict=True):
            p.grad=torch.randn_like(p)/8
            q.grad=p.grad.clone()
        t.optimizer.step()
        opt.step()
        t.state["global_step_samples"]+=16
        exec(t.lookahead,t.env)
        if (j+1)%6==0:
            with torch.no_grad():
                for w,q in zip(slow,ref.parameters()):
                    w.add_(q-w,alpha=.5)
                    q.copy_(w)
        for p,q in zip(model.parameters(),ref.parameters()):
            torch.testing.assert_close(p,q,atol=0,rtol=0)
            torch.testing.assert_close(t.optimizer.state[p],opt.state[q],atol=0,rtol=0)
            steps+=1
        if j==5:
            path=tmp/(name+".pt")
            save_checkpoint(t,path,"b2c16")
            for mutation in ("clear","drop","reorder","finite_change","rename"):
                ck=torch.load(path,map_location="cpu",weights_only=True)
                state=ck["optimizer"]["state"]
                if mutation=="clear":state.clear()
                elif mutation=="drop":state.pop(next(iter(state)))
                elif mutation=="reorder":ck["optimizer"]["param_groups"][0]["params"].reverse()
                elif mutation=="rename":ck["train_state"]["optimizer_name"]="SGD"
                else:next(iter(state.values()))["exp_avg"].flatten()[0]+=1
                bad=tmp/"bad.pt"
                torch.save(ck,bad)
                try:load_checkpoint(bad)
                except ValueError:pass
                else:raise AssertionError("accepted damaged state "+mutation)
            t=load_checkpoint(path,expected_optimizer=name)
            model=t.model
    return steps

def inference_probe():
    arenas=[]
    for n in (2,4,6):
        mp=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
        a=NativeArena(mp,[dict(x=300+i*150,y=300,angle=i/10) for i in range(n)],["scout"]*n,seed=n)
        if n!=2:
            for _ in range(15):a.advance([{}]*n)
        if n==4:a.match._eliminate_script(2)
        arenas.append(a)
    m=build_model("b2c16").eval()
    e=NetworkEvaluator(m)
    sizes=[]
    hook=m.register_forward_pre_hook(lambda _,args:sizes.append(len(args[0])))
    batch=e.evaluate_batch(arenas)
    hook.remove()
    assert sizes==[11,1],sizes
    # Read raw original forward outputs one seat at a time. No use of the
    # candidate's grouped gather, scatter, masking or seat-offset logic.
    with torch.inference_mode():
        for a,(values,priors) in zip(arenas,batch,strict=True):
            for i in range(a.n):
                sp,g,legal,cell,prep=encode(a,i)
                r=m(torch.tensor(sp[None]),torch.tensor(g[None]))[0]
                w,l,t=torch.softmax(r[1][0],0).tolist()
                np.testing.assert_allclose([values[i].whiteWinProb,values[i].whiteLossProb],[w+t/2,l+t/2],rtol=2e-5,atol=2e-6)
                assert not priors[i,~legal].any()
                if legal.any():
                    logits=r[0][0].reshape(-1,ACTION_COUNT,sp.shape[-1]**2+1)[0,:,-1 if prep else cell]
                    np.testing.assert_allclose(priors[i,legal],torch.softmax(logits[legal],0).numpy(),rtol=2e-5,atol=2e-6)
    return sizes

if __name__=="__main__":
    torch.manual_seed(411)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        out={name:optimizer_probe(name,Path(d)) for name in ("AdamW","Muon")}
    print(json.dumps(dict(parameter_step_comparisons=out,corruptions_rejected=10,
                          mixed_seat_forward_sizes=inference_probe(),scope="V15 CPU, fixed warmup, no strength claim")))
