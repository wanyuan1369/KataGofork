"""Player soft policy only: original Metrics channel 0 -> softened head 2."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parents[1]
SOURCES={"python/train.py":"a425910d96c0c7f66940e212b7c976bb1babf7d3","python/katago/train/metrics_pytorch.py":"ef32c0345743e222777e1765b1c73cc7418c5821","cpp/dataio/trainingwrite.cpp":"8a77a7efc101252bf66ae3f16a36f65fc0d71294","cpp/program/play.cpp":"0cf3f02e5c6cdfec4a1d42574006e51169e41010"}
def verify():
    for path,oid in SOURCES.items():
        raw=(ROOT/path).read_bytes()
        if hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=oid:raise RuntimeError("processed player-soft source drift "+path)
def target(int16,legal):
    verify()
    import torch
    if int16.dtype!=torch.int16 or legal.dtype!=torch.bool or int16.ndim!=2 or int16.shape!=legal.shape or (int16<0).any() or (int16[~legal]!=0).any() or (int16.sum(1)<=0).any():raise ValueError("invalid processed int16 policy")
    t=int16.float()
    t=t/t.sum(1,keepdim=True)
    t=(t+1e-7)*legal
    t=torch.pow(t,.25)
    return t/t.sum(1,keepdim=True)
def loss(metrics,policy,legal,int16,weight):
    from katatank.loss_policy import tank_loss
    if policy.ndim!=3 or policy.shape[1] not in (6,8) or policy[:,2].shape!=legal.shape:raise ValueError("player soft head")
    return tank_loss(metrics,"loss_policy_player_samplewise",policy[:,2].masked_fill(~legal,-5000.),target(int16,legal),weight,weight).sum()
