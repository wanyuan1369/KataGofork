"""One-decision memo for the unchanged public virtual-game certificates.

No cache survives a decision scope. Values are fully evaluated on an exact
primitive observation/configuration snapshot; a mutation, replacement input, or
profile change permanently disables memoization for this scope. No native
match state, process-global mutable cache, or authority to modify actions.
"""
import marshal
from katatank.duel_safe_fire import profile

def snapshot(o,c):
    # Public inputs are primitive JSON data. Marshal v2 preserves numeric
    # type/bits, dictionary insertion order, list order and all nested values
    # without executing user hooks or variable reference-count encoding.
    # Never deserialize these internal ephemeral fingerprints.
    return marshal.dumps([o,c],2)

class DecisionFireCache:
    def __init__(self,o,c):
        self.o=o;self.c=c;self.key=None;self.mode=profile()
        self.active=False;self.invalid=False
        self.short_cache=None;self.long_cache=None
        self.short_hits=0;self.long_hits=0
    def __enter__(self):
        if self.active or self.invalid:raise RuntimeError('one-use decision cache')
        self.active=True
        return self
    def __exit__(self,typ,value,trace):
        self.active=False;self.invalid=True;self.key=None
        self.o=self.c=self.short_cache=self.long_cache=None
        return False
    def usable(self,o,c):
        if not self.active or self.invalid:return False
        if o is not self.o or c is not self.c or profile()!=self.mode:
            self.invalid=True;self.short_cache=self.long_cache=None
            return False
        try:k=snapshot(o,c)
        except (TypeError,ValueError,OverflowError):k=None
        if k is None or self.key is not None and k!=self.key:
            self.invalid=True;self.short_cache=self.long_cache=None
            return False
        if self.key is None:self.key=k
        return True
    @staticmethod
    def short_compute(o,c):
        from katatank.duel_forward_cert import certifier
        from katatank.nn_features import ACTIONS
        gate=certifier(o,c)
        # Immutable discrete action-ID set shared by encoder and Guide.
        return frozenset(i for i,a in enumerate(ACTIONS[7:],7) if a['fire'] and gate(a))
    def short_ids(self,o,c):
        return self._short(o,c,self.usable(o,c))
    def _short(self,o,c,use):
        if use and self.short_cache is not None:
            self.short_hits+=1;return self.short_cache
        v=self.short_compute(o,c)
        if use:self.short_cache=v
        return v
    def long(self,o,c):
        return self._long(o,c,self.usable(o,c))
    def _long(self,o,c,use):
        from katatank.duel_flight_oracle import full_flight
        if use and self.long_cache is not None:
            self.long_hits+=1;return self.long_cache
        v=full_flight(o,c)
        if use:self.long_cache=v
        return v
    def bundle(self,o,c,include_long):
        # One full-input verification at the consumer boundary. Both pure
        # computations use the exact same observation/configuration in this
        # synchronous call; no mutable result is ever handed to the caller.
        use=self.usable(o,c)
        short=self._short(o,c,use)
        return short,self._long(o,c,use) if include_long else (False,0)

def run_policy(o,c,model,guide,encode_fn,decision_cache=None):
    """Shared execution branch used by the runner and exact policy replayer."""
    if decision_cache=='on':
        with DecisionFireCache(o,c) as cache:return guide.choose(o,c,model([encode_fn(o,c,cache)])[0],cache)
    if decision_cache not in (None,'off'):raise ValueError('unknown decision cache arm')
    return guide.choose(o,c,model([encode_fn(o,c)])[0])
