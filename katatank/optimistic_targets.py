"""Original optimistic W/L policy weighting, excluding undefined Go score terms.

Original Metrics 695-776 and 643-656. Placement utility is mapped to the
existing tank win/loss target; no territory score or score-error is invented.
Original full score-dependent branches remain in untouched Metrics.
"""
def optimistic_weights(value,td,td_logits,error):
    import torch
    n=value.shape[0]
    if value.shape!=(n,3) or td.shape!=(n,3,3) or td_logits.shape!=td.shape or error.shape!=(n,):
        raise ValueError("optimistic target shape")
    if not all(torch.isfinite(x).all() for x in (value,td,td_logits,error)) or (value<0).any() or (td<0).any() or (error<0).any():
        raise ValueError("optimistic target range")
    if not torch.allclose(value.sum(1),torch.ones_like(value[:,0]),atol=1e-6,rtol=0) or not torch.allclose(td.sum(2),torch.ones_like(td[:,:,0]),atol=1e-6,rtol=0):
        raise ValueError("optimistic target mass")
    # Only the original win-squared branch has a meaningful tank target.
    # Complete terminal trajectories have normal policy/terminal weights=1.
    long=torch.square(value[:,0]+.5*value[:,2])
    pred=torch.nn.functional.softmax(td_logits[:,2,:].detach(),dim=1)
    excess=(td[:,2,0]-td[:,2,1]-(pred[:,0]-pred[:,1]))/torch.sqrt(error.detach()+.0001)
    short=torch.sigmoid((excess-1.5)*3.)
    return long.detach().clamp(0.,1.),short.detach().clamp(0.,1.)

def optimistic_losses(metrics,policy,legal,target,value,td,post,weight):
    import torch
    from katatank.loss_policy import tank_loss
    if policy.ndim!=3 or policy.shape[1] not in (6,8) or policy[:,0].shape!=legal.shape or target.shape!=legal.shape or legal.dtype!=torch.bool or len(post)!=15:
        raise ValueError("optimistic policy shape")
    if not torch.isfinite(target).all() or (target<0).any() or (target[~legal]!=0).any() or not torch.allclose(target.sum(1),torch.ones_like(target[:,0]),atol=1e-6,rtol=0):
        raise ValueError("optimistic policy targets")
    long,short=optimistic_weights(value,td,post[2],post[12])
    def loss(head,w):
        return tank_loss(metrics,"loss_policy_player_samplewise",policy[:,head].masked_fill(~legal,-5000.),target,w,weight).sum()
    return .1*loss(4,long),.2*loss(5,short)
