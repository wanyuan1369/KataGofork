"""Independent numeric soft policy and error loss/gradient oracle."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.nn_model import build_model,verify
from katatank.auxiliary_targets import auxiliary_losses,soft_target
from katatank.loss_policy import tank_loss
from katatank.nn_features import ACTION_COUNT
def main():
    verify()
    from katago.train.metrics_pytorch import Metrics
    torch.manual_seed(118);torch.set_num_threads(2)
    model=build_model("b2c16");metrics=Metrics(1,model);metrics.policy_len=ACTION_COUNT
    rng=np.random.default_rng(318);count=0
    for _ in range(100):
        n=3;A=ACTION_COUNT
        legal=rng.random((n,A))>.4;legal[:,0]=True
        v=rng.integers(0,10,size=(n,A))*legal;v[:,0]=1
        raw=torch.tensor(rng.normal(size=(n,6,A)),dtype=torch.float64,requires_grad=True)
        tdlogits=torch.tensor(rng.normal(size=(n,3,3)),dtype=torch.float64,requires_grad=True)
        err=torch.tensor(rng.uniform(0,2,size=n),dtype=torch.float64,requires_grad=True)
        td=rng.random((n,3,3));td/=td.sum(axis=2,keepdims=True)
        w=rng.uniform(.1,1,size=n)
        mask=torch.from_numpy(legal);visits=torch.from_numpy(v)
        output=[None]*15;output[2]=tdlogits;output[12]=err
        a,b=auxiliary_losses(metrics,raw.masked_fill(~mask[:,None,:],-torch.inf),mask,visits,output,torch.from_numpy(td),torch.from_numpy(w))
        x=raw.detach().numpy()
        target=((v/v.sum(axis=1,keepdims=True)+1e-7)*legal)**.25;target/=target.sum(axis=1,keepdims=True)
        logits=np.where(legal,x[:,2],-5000.)
        logp=logits-np.logaddexp.reduce(logits,axis=1,keepdims=True)
        expected=-(w*w*(target*logp).sum(1)).sum()
        np.testing.assert_allclose(float(a.detach()),expected,rtol=3e-7,atol=3e-7)
        z=tdlogits.detach().numpy()[:,2];p=np.exp(z-np.logaddexp.reduce(z,axis=1,keepdims=True))
        truth=td[:,2,0]-td[:,2,1];target_error=(p[:,0]-p[:,1]-truth)**2+1e-8
        diff=err.detach().numpy()-target_error
        huber=np.where(np.abs(diff)>.4,.4*np.abs(diff)-.08,.5*diff**2)
        np.testing.assert_allclose(float(b.detach()),(2*w*w*huber).sum(),atol=1e-12,rtol=1e-12)
        (8*a+b).backward()
        np.testing.assert_allclose(err.grad.numpy(),2*w*w*np.clip(diff,-.4,.4),atol=1e-12,rtol=1e-12)
        expected_grad=8*w[:,None]**2*(np.exp(logp)-target)*legal
        np.testing.assert_allclose(raw.grad.numpy()[:,2],expected_grad,atol=3e-7,rtol=3e-7)
        assert tdlogits.grad is None
        assert np.all(raw.grad.numpy()[:,:2]==0) and np.all(raw.grad.numpy()[:,3:]==0)
        count+=n
    for invalid in (torch.tensor([[1,1]]),torch.tensor([[0,0]]),torch.tensor([[1,-1]])):
        try:soft_target(invalid,torch.tensor([[True,False]]))
        except ValueError:pass
        else:raise AssertionError("invalid visit target accepted")
    for name in ("loss_ownership_samplewise","loss_seki_samplewise","loss_td_score_samplewise"):
        try:tank_loss(metrics,name,auxiliary=True)
        except ValueError:pass
        else:raise AssertionError("Go-only loss enabled")
    print(json.dumps(dict(auxiliary_reference_rows=count,soft_and_error_gradients_match=True,td_target_detached=True,invalid_visits_rejected=3,go_only_disabled=True)))
if __name__=="__main__":main()
