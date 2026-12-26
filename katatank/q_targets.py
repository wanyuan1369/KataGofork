"""Original win/loss Q loss with tank marginal search values.
No score-difference target exists in the current tank utility.
"""
def winloss_loss(metrics,policy,q,visits,legal,weight):
    import torch
    if policy.ndim!=3 or policy.shape[1]!=8 or q.shape!=visits.shape or q.shape!=legal.shape or q.shape!=policy[:,6,:].shape:
        raise ValueError("Q target shapes")
    if not torch.isfinite(q).all() or (q.abs()>1).any() or (visits<0).any() or (visits[~legal]!=0).any() or (q[visits==0]!=0).any():
        raise ValueError("invalid marginal Q targets")
    pred=policy[:,6,:].masked_fill(~legal,0.)
    if not torch.isfinite(pred).all():raise ValueError("nonfinite Q prediction")
    unused=torch.zeros_like(q)
    from katatank.loss_policy import original_q_winloss
    return original_q_winloss(metrics,pred,unused,q,unused,visits.to(q.dtype),weight)
