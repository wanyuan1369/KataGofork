"""Independent win/loss-only optimistic policy loss and gradient oracle."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from katatank.nn_model import build_model
from katatank.optimistic_targets import optimistic_weights,optimistic_losses
from katatank.nn_features import ACTION_COUNT
def main():
    torch.manual_seed(672);torch.set_num_threads(2)
    model=build_model("b2c16")
    from katago.train.metrics_pytorch import Metrics
    m=Metrics(1,model);m.policy_len=ACTION_COUNT
    rng=np.random.default_rng(84)
    rows=0
    for _ in range(100):
        n=3;a=ACTION_COUNT
        mask=rng.random((n,a))>.4;mask[:,0]=True
        v=rng.integers(0,10,size=(n,a))*mask;v[:,0]=1
        target=v/v.sum(1,keepdims=True)
        value=rng.random((n,3));value/=value.sum(1,keepdims=True)
        td=rng.random((n,3,3));td/=td.sum(2,keepdims=True)
        z=rng.normal(size=(n,3,3))
        err=rng.uniform(0,2,n)
        w=rng.uniform(.1,1,n)
        raw=torch.tensor(rng.normal(size=(n,6,a)),dtype=torch.float64,requires_grad=True)
        zt=torch.tensor(z,requires_grad=True);et=torch.tensor(err,requires_grad=True)
        tv=torch.tensor(value,requires_grad=True);tt=torch.tensor(td,requires_grad=True)
        legal=torch.from_numpy(mask);t=torch.from_numpy(target);weight=torch.from_numpy(w)
        post=[None]*15;post[2]=zt;post[12]=et
        x,y=optimistic_losses(m,raw.masked_fill(~legal[:,None,:],-torch.inf),legal,t,tv,tt,post,weight)
        long=(value[:,0]+.5*value[:,2])**2
        q=np.exp(z[:,2]-np.logaddexp.reduce(z[:,2],axis=1,keepdims=True))
        excess=(td[:,2,0]-td[:,2,1]-q[:,0]+q[:,1])/np.sqrt(err+.0001)
        short=np.exp(-np.logaddexp(0,-3*(excess-1.5)))
        expected=[];grad=np.zeros((n,6,a))
        for h,scale,weights in ((4,.1,long),(5,.2,short)):
            logits=np.where(mask,raw.detach().numpy()[:,h],-5000.)
            logp=logits-np.logaddexp.reduce(logits,axis=1,keepdims=True)
            expected.append(-scale*(target*logp*(weights*w)[:,None]).sum())
            grad[:,h]=scale*(weights*w)[:,None]*(np.exp(logp)-target)*mask
        np.testing.assert_allclose([float(x.detach()),float(y.detach())],expected,atol=1e-10,rtol=1e-10)
        (x+y).backward()
        np.testing.assert_allclose(raw.grad.numpy(),grad,atol=1e-10,rtol=1e-10)
        assert all(k.grad is None for k in (zt,et,tv,tt))
        rows+=n
    value=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    td=torch.ones(3,3,3)/3
    long,short=optimistic_weights(value,td,torch.zeros_like(td),torch.zeros(3))
    torch.testing.assert_close(long,torch.tensor([1.,0.,.25]),rtol=0,atol=0)
    for bad in (torch.tensor([-1.,0.,0.]),torch.tensor([float("nan"),0.,0.])):
        try:optimistic_weights(value,td,torch.zeros_like(td),bad)
        except ValueError:pass
        else:raise AssertionError("invalid error accepted")
    print(json.dumps(dict(optimistic_reference_rows=rows,original_winloss_gradients_match=True,detached_value_and_error=True,undefined_score_terms_excluded=True,invalid_error_rejected=2)))
if __name__=="__main__":main()
