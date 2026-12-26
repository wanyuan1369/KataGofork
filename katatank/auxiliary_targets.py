"""Two original reusable auxiliary objectives, with tank legal-action mask.
Only use actual search visits and existing verified TD labels.
"""
def soft_target(visits,legal):
    import torch
    if visits.ndim!=2 or visits.shape!=legal.shape or legal.dtype!=torch.bool or not torch.isfinite(visits).all() or (visits<0).any() or (visits[~legal]!=0).any() or (visits.sum(1)<=0).any():
        raise ValueError("invalid soft policy visits")
    target=visits.float()/visits.sum(1,keepdim=True)
    # Exact original metrics_pytorch.py L600–602, with tank legal mask.
    target=(target+1e-7)*legal
    target=torch.pow(target,.25)
    target/=target.sum(1,keepdim=True)
    return target

def auxiliary_losses(metrics,policy,legal,visits,output,td,weight):
    import torch
    from katatank.loss_policy import tank_loss
    if policy.ndim!=3 or policy.shape[1] not in (6,8) or policy[:,2].shape!=legal.shape or len(output)!=15:
        raise ValueError("invalid auxiliary output")
    target=soft_target(visits,legal)
    if td.shape!=output[2].shape or not torch.isfinite(td).all() or (td<0).any() or not torch.allclose(td.sum(2),torch.ones_like(td[:,:,0]),atol=1e-6,rtol=0):
        raise ValueError("invalid auxiliary TD labels")
    soft=tank_loss(metrics,"loss_policy_player_samplewise",policy[:,2].masked_fill(~legal,-5000.),target,weight,weight).sum()
    error=tank_loss(metrics,"loss_shortterm_value_error_samplewise",output[12],output[2],td,weight,weight,auxiliary=True).sum()
    return soft,error
