"""Explicit offline-only root hook; defaults in existing search stay untouched."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from threading import Lock
import numpy as np
from katatank.duel_root_prior import Stream
from katatank.nn_features import encode
from katatank.simultaneous_search import SimultaneousSearch
from katatank.wave_search import WaveSearch

@dataclass(frozen=True)
class RootPriorConfig:
    temperature: float
    noise: bool
    concentration: float = 10.83
    mix: float = .25

    def __post_init__(self):
        if type(self.noise) is not bool or not all(math.isfinite(x) for x in (self.temperature,self.concentration,self.mix)) or self.temperature<=0 or self.concentration<=0 or not 0<=self.mix<=1:
            raise ValueError('invalid root prior configuration')

class RootPriorContext:
    """A caller-owned pair of independently seeded original Rand streams.
    Reuse in sequential games/roots only; records include stream draw indices.
    No hidden global generator or shared evaluator state.
    """
    def __init__(self, library, seat_seeds, config):
        if not isinstance(config,RootPriorConfig) or len(seat_seeds)!=2 or seat_seeds[0]==seat_seeds[1] or any(type(s) is not int or not 0<=s<2**64 for s in seat_seeds):
            raise ValueError('need independent explicit seat seeds')
        self.config=config;self.library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest()
        self.streams=[];self.lock=Lock();self.closed=False
        try:
            for s in seat_seeds:self.streams.append(Stream(library,s))
        except Exception:
            self.close();raise
        self.root_calls=0;self.failed=False
    def close(self):
        with self.lock:
            self.closed=True
            for stream in self.streams:stream.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def apply(self,arena,prior):
        with self.lock:
            if self.closed or self.failed or arena.n!=2 or arena.terminal:raise ValueError('live 2P root and unfailed streams required')
            # Read only from legitimate encoder mask, never derive legality from >0.
            masks=np.stack([encode(arena,i)[2] for i in range(2)])
            p=prior.copy();records=[]
            cfg=self.config
            try:
                for i in range(2):
                    if not masks[i].any():
                        if p[i].any():raise ValueError('dead policy')
                        records.append(dict(seat=i,live=False,legal=masks[i].tolist(),raw_normalized=p[i].tolist(),noise_call=None))
                        continue
                    rec=self.streams[i].apply(p[i],masks[i],is_root=True,temp=cfg.temperature,noise=cfg.noise,concentration=cfg.concentration,mix=cfg.mix)
                    # Exact identity when there is no transformation; original
                    # network marginal is double, C helper policy is float.
                    if cfg.temperature!=1 or cfg.noise:
                        p[i]=rec['root_policy']
                    if (p[i,~masks[i]]!=0).any() or (p[i]<0).any() or abs(p[i].sum()-1)>2e-6 or not np.isfinite(p[i]).all():raise ValueError('invalid root result')
                    rec.update(seat=i,live=True,raw_normalized=prior[i].tolist(),applied_policy=p[i].tolist())
                    records.append(rec)
            except Exception:
                self.failed=True;raise
            trace=dict(root_call=self.root_calls,tick=arena.tick,library_sha256=self.library_sha256,seats=records)
            self.root_calls+=1
            return p,trace

class _RootPriorMixin:
    def __init__(self,*args,root_prior=None,**kw):
        super().__init__(*args,**kw)
        if root_prior is not None and not isinstance(root_prior,RootPriorContext):raise TypeError('invalid root context')
        self.root_prior_context=root_prior;self.root_prior_trace=None
    def _init(self,arena,depth,evaluation=None):
        if depth==0 and self.root_prior_context is not None and (arena.n!=2 or arena.terminal):
            raise ValueError('root prior only for live 2P game')
        node,new=super()._init(arena,depth,evaluation)
        if depth==0 and new and self.root_prior_context is not None:
            if self.root_prior_trace is not None:raise RuntimeError('duplicate root')
            node.priors,self.root_prior_trace=self.root_prior_context.apply(arena,node.priors)
        return node,new

class RootPriorSimultaneousSearch(_RootPriorMixin,SimultaneousSearch):pass
class RootPriorWaveSearch(_RootPriorMixin,WaveSearch):pass
