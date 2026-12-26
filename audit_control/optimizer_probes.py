"""Independent optimizer reference, no candidate tests imported."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
def main():
    torch.manual_seed(991);torch.set_num_threads(2)
    m=build_model("b2c16");t=TrainerStep(m,32)
    checked=0
    for samples,div in [(0,20),(250000,14),(500000,10),(750000,7),(1000000,5),(1250000,3),(1500000,2),(1750000,1.4),(2000000,1)]:
        t.state["global_step_samples"]=samples
        t.env["update_and_return_lr_and_wd"]("never")
        for g in t.optimizer.param_groups:
            name=g["group_name"];scale=.5 if name in ("output","output_noreg") else 1.
            wd=(1e-8 if name in ("input_noreg","noreg","output_noreg") else 5e-7 if name in ("normal_attn","normal_gab","gab_mlp","tab_module") else 1e-6)*32/256
            assert abs(g["lr"]-3e-5/div*scale/.5)<1e-15
            assert abs(g["weight_decay"]-wd)<1e-15
            checked+=1
    t.state["global_step_samples"]=0;t.env["update_and_return_lr_and_wd"]("never")
    group=t.optimizer.param_groups[0];p=group["params"][0];p0=p.detach().clone()
    expected=p0.clone();momentum=torch.zeros_like(expected)
    for k in range(6):
        t.optimizer.zero_grad(set_to_none=True)
        p.grad=torch.full_like(p,.125)
        momentum=.9*momentum+(.125+group["weight_decay"]*expected)
        expected=expected-group["lr"]*momentum
        if k==5:expected=p0+.5*(expected-p0)
        t.optimizer.step();exec(t.lookahead,t.env)
        torch.testing.assert_close(p,expected,atol=2e-7,rtol=1e-6)
    assert t.env["lookahead_counter"]==0
    print(json.dumps(dict(schedule_group_checks=checked,lookahead_steps=6,reference_match=True)))
if __name__=="__main__":main()
