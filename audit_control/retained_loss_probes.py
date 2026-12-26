"""Independent runtime activation guard and original Go reference identity."""
import sys,json,inspect
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from katatank.loss_policy import METHODS,TERMS,tank_loss,original_go_reference
from katatank.nn_model import build_model
from katatank.trainer_step import TrainerStep
def main():
    torch.manual_seed(35);torch.set_num_threads(2)
    original,metrics=original_go_reference()
    from katago.train.metrics_pytorch import Metrics
    from katago.train.model_pytorch import Model
    assert type(original) is Model and type(metrics) is Metrics
    assert Path(inspect.getsourcefile(Metrics)).resolve()==Path("python/katago/train/metrics_pytorch.py").resolve()
    assert original.conv_spatial.in_channels==22 and original.linear_global.in_features==19
    assert original.policy_head.conv2p.out_channels==original.policy_head.num_policy_outputs
    blocked=0
    for method,status in METHODS.items():
        if status!="active":
            try:tank_loss(metrics,method)
            except ValueError:blocked+=1
            else:raise AssertionError(method)
    try:TrainerStep(original,2)
    except ValueError:pass
    else:raise AssertionError("original Go model accepted by tank optimizer")
    tank=build_model("b2c16");TrainerStep(tank,2)
    logits=torch.tensor([[.1,.5,.4]]);labels=torch.tensor([[.3,.2,.5]]);w=torch.ones(1)
    torch.testing.assert_close(tank_loss(metrics,"loss_value_samplewise",logits,labels,w,w),metrics.loss_value_samplewise(logits,labels,w,w),rtol=0,atol=0)
    print(json.dumps(dict(original_methods=len(METHODS),original_loss_terms=len(TERMS),inactive_methods_blocked=blocked,original_go_model_rejected_by_tank_optimizer=True,original_callable_identity=True)))
if __name__=="__main__":main()
