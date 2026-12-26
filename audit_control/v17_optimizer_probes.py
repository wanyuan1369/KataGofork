"""Independent fson-SGD decay oracle; no candidate smoke imports."""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
def main():
    torch.manual_seed(192);torch.set_num_threads(2)
    results=[]
    for name in ("b7c96h3tfrs-fson-silu","b5c192h3nbttfrs-fson-silu"):
        t=TrainerStep(build_model(name),32)
        base=t.state
        assert base["modelnorm_normal_baseline"]>0 and base["modelnorm_input_baseline"]>0
        groups=t.optimizer.param_groups
        assert {id(p) for g in groups for p in g["params"]}=={id(p) for p in t.model.parameters()}
        count=0
        for ratio in (.5,1.,2.):
            for sample,div in ((0,20),(500000,10),(2000000,1)):
                t.state["global_step_samples"]=sample
                for k in ("normal","input"):
                    metric="norm_"+k+"_batch"
                    t.running["sums"][metric]=base["modelnorm_"+k+"_baseline"]*ratio*3
                    t.running["weights"][metric]=3
                t.env["update_and_return_lr_and_wd"]("never")
                w=(1/div)**.75;adaptive=2**(2*math.tanh(math.log(ratio)*3))
                for g in groups:
                    k=g["group_name"];scale=.5 if k in ("output","output_noreg") else 1.
                    assert abs(g["lr"]-3e-5/div*scale/.5)<1e-14
                    if k in ("input_noreg","noreg"):expected=1e-6*w*32/256
                    elif k=="output_noreg":expected=1e-8*32/256
                    elif k=="output":expected=1e-6*32/256
                    else:
                        fac={"input":1.,"normal":1.,"normal_attn":.5,"normal_gab":.3,"gab_mlp":.1,"tab_module":.1,"normal_gamma":.125}[k]
                        expected=.00125*32/256*w*adaptive*fac
                    assert math.isclose(g["weight_decay"],expected,rel_tol=1e-10,abs_tol=1e-15),(name,k,g["weight_decay"],expected)
                    count+=1
        results.append(dict(config=name,adaptive_decay_checks=count,ratios=[.5,1,2]))
    print(json.dumps(dict(v17_optimizer_reference=results)))
if __name__=="__main__":main()
