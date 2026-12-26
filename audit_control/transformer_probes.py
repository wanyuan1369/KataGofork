"""Independent differential comparison with actual original Model.
No candidate smoke imports. Weight mapping is test-only, not training.
"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
from katatank.nn_model import build_model,verify
from katatank.nn_features import POS_LEN,SPATIAL,GLOBAL,ACTION_COUNT
def main():
    verify()
    from katago.train import modelconfigs,model_pytorch
    torch.manual_seed(190);torch.set_num_threads(2)
    names=("b7c96h3tfrs-fson-silu","b5c192h3nbttfrs-fson-silu")
    results=[]
    assert GLOBAL==16+6*21+1 # original score-belief directly reads last global feature
    for name in names:
        original=model_pytorch.Model(modelconfigs.get_config(name),POS_LEN);original.initialize()
        adapted=build_model(name)
        os=original.state_dict();ns=adapted.state_dict()
        assert set(os)==set(ns)
        changed=set()
        for k,v in os.items():
            if ns[k].shape==v.shape:ns[k]=v.clone()
            elif k=="conv_spatial.weight":
                ns[k].zero_();ns[k][:,:22].copy_(v);changed.add(k)
            elif k=="linear_global.weight":
                ns[k].zero_();ns[k][:,:18].copy_(v[:,:18]);ns[k][:,-1].copy_(v[:,-1]);changed.add(k)
            elif k in ("policy_head.conv2p.weight","policy_head.linear_pass2.weight"):
                ns[k]=v.repeat_interleave(ACTION_COUNT,dim=0);changed.add(k)
            else:raise AssertionError("unexpected shape change: "+k)
        assert changed=={"conv_spatial.weight","linear_global.weight","policy_head.conv2p.weight","policy_head.linear_pass2.weight"}
        adapted.load_state_dict(ns,strict=True)
        original.eval();adapted.eval()
        x=torch.randn(2,22,POS_LEN,POS_LEN)*.1
        x[:,0]=1;x[0,0,13:,:]=0;x[1,0,:4,:3]=0
        x=x*x[:,0:1]
        g=torch.randn(2,19)*.1
        xx=torch.zeros(2,SPATIAL,POS_LEN,POS_LEN);xx[:,:22]=x
        gg=torch.zeros(2,GLOBAL);gg[:,:18]=g[:,:18];gg[:,-1]=g[:,-1]
        a=original(x,g)[0];b=adapted(xx,gg)[0]
        expanded=b[0].reshape(2,a[0].shape[1],ACTION_COUNT,POS_LEN*POS_LEN+1)
        torch.testing.assert_close(expanded,a[0].unsqueeze(2).expand_as(expanded),rtol=2e-4,atol=2e-4)
        assert len(a)==len(b)==9
        for index,(z,y) in enumerate(zip(a[1:],b[1:]),1):
            torch.testing.assert_close(z,y,rtol=2e-4,atol=2e-4,msg=lambda msg:f"raw output {index}: {msg}")
        # Identical scalar objective through original policy/value heads.
        (a[0][:,:,-1].square().mean()+a[1].square().mean()).backward()
        (expanded[:,:,0,-1].square().mean()+b[1].square().mean()).backward()
        bp=dict(adapted.named_parameters());count=0
        for k,p in original.named_parameters():
            if not k.startswith("blocks."):continue
            q=bp[k]
            assert (p.grad is None)==(q.grad is None),k
            if p.grad is not None:
                torch.testing.assert_close(p.grad,q.grad,rtol=2e-3,atol=2e-5);count+=1
        assert count>0
        results.append(dict(config=name,changed_shapes=sorted(changed),all_nine_outputs=True,trunk_gradient_tensors=count))
    print(json.dumps(dict(transformer_differential=results)))
if __name__=="__main__":main()
