"""Offline 2P joint-root adaptation of pinned KataGo cheap-search limits.

One draw per joint root, not per alternating Go ply. Fresh search each root
(no carry-tree semantics). No Go score centering, symmetry, hint, asymmetry,
reduceVisits or reanalysis. Default trainer/collector deliberately untouched.
"""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class Cap:
    budget:int
    cheap:bool
    initial_row_weight:float
    noise:bool
    temperature:float
    coverage:bool
    draw:float

def cap(draw:float,*,force_full=False):
    if not math.isfinite(draw) or not 0<=draw<1 or type(force_full) is not bool:raise ValueError("explicit uniform draw")
    cheap=not force_full and draw<.75
    return Cap(8 if cheap else 16,cheap,0. if cheap else 1.,not cheap,1. if cheap else 1.1,not cheap,draw)

def surprise_weights(initial,policy,value):
    """Numerical adaptation of play.cpp 2286-2361, no reanalysis.
    Inputs explicitly supplied; not a Tank value/policy-surprise estimator.
    Used only with contiguous complete-game rows, or synthetic math fixtures.
    Float32 initial/final weights, original intermediate double.
    """
    w=np.asarray(initial,np.float32).copy();p=np.asarray(policy,np.float64);v=np.asarray(value,np.float64)
    if w.ndim!=1 or not len(w) or p.shape!=w.shape or v.shape!=w.shape or not np.isfinite([w,p,v]).all() or np.any(w<0) or np.any(w>1) or np.any(p<0) or np.any(v<0):raise ValueError("invalid surprise inputs")
    s=sum(float(x) for x in w)
    if s<1:return w
    ap=sum(float(a)*b for a,b in zip(w,p))/s
    av=sum(float(a)*b for a,b in zip(w,v))/s
    vw=.1*min(1.,av/.010)
    pp=[float(a)*b+(1-float(a))*max(0.,b-1.5*ap) for a,b in zip(w,p)]
    vv=[float(a)*b for a,b in zip(w,v)]
    ps=max(sum(pp),1e-10);vs=max(sum(vv),1e-10)
    return np.asarray([(1-.5-vw)*a+.5*b*s/ps+vw*c*s/vs for a,b,c in zip(w,pp,vv)],np.float32)

def resolved(weight,draw):
    """Original probabilistic resolution; never edits source rows or TD."""
    if not math.isfinite(weight) or not math.isfinite(draw) or not 0<=draw<1:raise ValueError("invalid weight resolution")
    w=max(0.,float(np.float32(weight)));f=math.floor(w)
    return f+int(draw<w-f)
