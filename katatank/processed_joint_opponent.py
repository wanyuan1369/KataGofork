"""Paired intact simultaneous 2P V2 targets, not copied opponent commands."""
import numpy as np
from katatank.nn_features import ACTION_COUNT,POS_LEN
from katatank.policy_target_schema import validate_targets,SCHEMA
from katatank.processed_player_soft import target as soft_target
def paired(data):
    if (data['schema'],data['source'])!=(SCHEMA,'simultaneous_marginal_search'):
        raise ValueError('R115 intact paired V2 only')
    validate_targets(data)
    seat,tick=data['seat'],data['tick']
    if len(seat)%2 or not np.array_equal(seat.reshape(-1,2),np.broadcast_to([0,1],(len(seat)//2,2))) or not np.array_equal(tick[::2],tick[1::2]) or len(np.unique(tick[::2]))!=len(tick)//2:
        raise ValueError('R115 unique simultaneous pair')
    if not np.array_equal(data['chosen'].reshape(-1,2),data['joint_replay']):
        raise ValueError('R115 full joint action tape')
    idx=np.arange(len(seat))^1
    return idx
def loss(metrics,model,raw,cell,prep,data,rows,weight):
    import torch
    from katatank.loss_policy import tank_loss
    rival=paired(data)[rows];device=cell.device
    legal=torch.from_numpy(data['legal'][rival]).to(device)
    counts=torch.from_numpy(data['target_int16'][rival]).to(device)
    target=counts.float();target=target/target.sum(1,keepdim=True)
    logits=raw[0][0].reshape(len(rows),model.policy_head.num_policy_outputs,ACTION_COUNT,POS_LEN*POS_LEN+1)
    index=torch.where(prep,POS_LEN*POS_LEN,cell).reshape(-1,1,1,1).expand(-1,logits.shape[1],ACTION_COUNT,1)
    p=logits.gather(3,index).squeeze(3)
    def term(head,t):
        return tank_loss(metrics,'loss_policy_opponent_samplewise',p[:,head].masked_fill(~legal,-5000.),t,weight,weight,trajectory_auxiliary=True).sum()
    return term(1,target),8.*term(3,soft_target(counts,legal))
