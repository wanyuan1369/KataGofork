"""Tank trajectory labels from already verified real game records.
Opponent = uniformly sampled live rival at same simultaneous decision.
Future = signed own-versus-any-rival raster occupancy (overlap cancels).
Variance time = original turn-weighted squared W/L changes, per seat.
No original score/ownership labels, no claims of Go target equivalence.
"""
import numpy as np
from katatank.nn_features import ACTIONS,ACTION_COUNT,POS_LEN,encode

def derive(data,initial):
    from katatank.search_data import validate
    validate(data,initial,data["model_fingerprint"])
    seats=data["seat"];ticks=data["tick"]//4;n=initial.n;steps=len(data["joint_replay"]);m=len(seats)
    occupancy=np.zeros((steps+1,n,POS_LEN,POS_LEN),np.float32)
    groups=[[] for _ in range(steps)]
    for row,(t,i) in enumerate(zip(ticks,seats)):
        groups[int(t)].append(row);occupancy[t,i]=data["spatial"][row,4]
    # The final frame is not a training row. Reconstruct from actual native replay.
    a=initial.clone()
    for joint in data["joint_replay"]:
        a.advance([dict(ACTIONS[k]) if k>=0 else {} for k in joint])
    if not a.terminal:raise ValueError("trajectory terminal")
    for i in range(n):occupancy[-1,i]=encode(a,i)[0][4]
    opponent=np.zeros((m,ACTION_COUNT),np.float32);legal=np.zeros((m,ACTION_COUNT),bool)
    future=np.empty((m,2,POS_LEN,POS_LEN),np.float32);variance=np.empty(m,np.float32)
    v=data["search_visits"].astype(np.float64);v/=v.sum(1,keepdims=True)
    for row,(t,i) in enumerate(zip(ticks,seats)):
        rivals=[j for j in groups[t] if seats[j]!=i]
        if not rivals:raise ValueError("missing live opponents")
        opponent[row]=v[rivals].mean(0);legal[row]=data["legal"][rivals].any(0)
        for k,h in enumerate((8,32)):
            frame=occupancy[min(int(t)+h,steps)]
            other=np.delete(frame,int(i),axis=0).max(0)
            future[row,k]=frame[i]-other
    # Equivalent suffix recurrence to upstream trainingwrite.cpp 600–613:
    # V[j] = sum_{i>j} (i-j)*(wl[i]-wl[i-1])^2.
    for i in range(n):
        rows=np.flatnonzero(seats==i)
        seq=np.append(data["root_values"][ticks[rows],i,0].astype(np.float64),2*float(data["terminal_points"][i])/100-1)
        energy=0.;weighted=0.
        for j in reversed(range(len(rows))):
            energy+=(seq[j+1]-seq[j])**2
            weighted+=energy
            variance[rows[j]]=weighted
    return dict(opponent_policy=opponent,opponent_legal=legal,future_position=future,variance_time=variance)

def trajectory_losses(metrics,model,raw,sp,cell,prep,data,rows,weight):
    import torch
    from katatank.loss_policy import tank_loss
    from katatank.auxiliary_targets import soft_target
    dev=sp.device
    target,legal,future,variance=[torch.as_tensor(data[k][rows],device=dev) for k in ("opponent_policy","opponent_legal","future_position","variance_time")]
    if target.shape!=(len(rows),ACTION_COUNT) or legal.shape!=target.shape or legal.dtype!=torch.bool or not torch.isfinite(target).all() or (target<0).any() or (target[~legal]!=0).any() or not torch.allclose(target.sum(1),torch.ones_like(weight),atol=1e-6,rtol=0):
        raise ValueError("invalid opponent distribution")
    if future.shape!=(len(rows),2,POS_LEN,POS_LEN) or not torch.isfinite(future).all() or (future.abs()>1).any() or variance.shape!=weight.shape or not torch.isfinite(variance).all() or (variance<0).any():
        raise ValueError("invalid trajectory targets")
    # The player's legal actions may differ from opponents' during preparation.
    # Gather original raw heads 1/3 at the observing tank's location, mask by
    # the union of live rivals' legal actions, never by the player's mask.
    logits=raw[0][0].reshape(len(rows),model.policy_head.num_policy_outputs,ACTION_COUNT,POS_LEN*POS_LEN+1)
    index=torch.where(prep,POS_LEN*POS_LEN,cell).reshape(-1,1,1,1).expand(-1,logits.shape[1],ACTION_COUNT,1)
    p=logits.gather(3,index).squeeze(3)
    args=dict(trajectory_auxiliary=True)
    hard=tank_loss(metrics,"loss_policy_opponent_samplewise",p[:,1].masked_fill(~legal,-5000.),target,weight,weight,**args).sum()
    soft=tank_loss(metrics,"loss_policy_opponent_samplewise",p[:,3].masked_fill(~legal,-5000.),soft_target(target,legal),weight,weight,**args).sum()
    post=model.postprocess_output(raw)[0];mask=sp[:,0];area=mask.sum((1,2))
    pos=tank_loss(metrics,"loss_futurepos_samplewise",post[6],future,weight,mask,area,weight,**args).sum()
    var=tank_loss(metrics,"loss_variance_time_samplewise",post[11],variance,weight,weight,**args).sum()
    return hard,8.*soft,pos,var
