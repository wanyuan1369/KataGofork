"""Independent checkpoint rejection and continuation probes. No candidate tests."""
import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
from katatank.checkpoint import save_checkpoint,load_checkpoint

def reject(fn):
    try:fn()
    except (ValueError,RuntimeError,KeyError):return True
    return False

def advance(t):
    t.env["update_and_return_lr_and_wd"]("never")
    t.optimizer.zero_grad(set_to_none=True)
    for p in t.model.parameters():p.grad=torch.full_like(p,.125)
    t.optimizer.step()
    t.state["global_step_samples"]+=t.batch_size
    exec(t.lookahead,t.env)

def main():
    torch.manual_seed(901);torch.set_num_threads(2)
    t=TrainerStep(build_model("b2c16"),8)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"good.ckpt";bad=Path(d)/"bad.ckpt"
        advance(t)
        assert reject(lambda:save_checkpoint(t,p,"b2c16"))
        for _ in range(5):advance(t)
        save_checkpoint(t,p,"b2c16")
        raw=torch.load(p,weights_only=True,map_location="cpu")
        assert raw["train_state"]["global_step_samples"]==48
        assert reject(lambda:load_checkpoint(p,expected_batch=7))
        for k in ("schema","weights","momentum","missing_optimizer","sample_count"):
            x=torch.load(p,weights_only=True,map_location="cpu")
            if k=="schema":x["train_state"]["tank_schema"]="go"
            elif k=="weights":next(iter(x["model"].values())).flatten()[0]+=1
            elif k=="momentum":next(iter(x["optimizer"]["state"].values()))["momentum_buffer"].flatten()[0]=float("nan")
            elif k=="missing_optimizer":del x["optimizer"]
            else:x["train_state"]["global_step_samples"]+=1
            torch.save(x,bad)
            assert reject(lambda:load_checkpoint(bad)),k
        u=load_checkpoint(p,expected_config="b2c16",expected_batch=8)
        for _ in range(6):
            advance(t);advance(u)
        assert t.state["global_step_samples"]==u.state["global_step_samples"]==96
        for a,b in zip(t.model.parameters(),u.model.parameters()):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            torch.testing.assert_close(t.optimizer.state[a]["momentum_buffer"],u.optimizer.state[b]["momentum_buffer"],rtol=0,atol=0)
        print(json.dumps(dict(rejected_cases=7,resume_steps=6,all_parameters_and_momentum_equal=True)))
if __name__=="__main__":main()
