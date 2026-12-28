"""Search-facing state adapter for the supplied C referee.
Not KataGo search itself: no policy, neural inference or new search algorithm.
"""
from copy import copy,deepcopy
from ctypes import byref
import math
from katatank.referee_build import load
from katatank.duel_public_copy import copy_observation

def _idle(o,c):return {}

def action(raw):
    if not isinstance(raw,dict):raise ValueError("action must be dict")
    result={}
    for key in ("move","turn"):
        value=raw.get(key,0)
        if type(value) not in (int,float) or not math.isfinite(value) or not -1<=value<=1:
            raise ValueError(key)
        result[key]=float(value)
    result["fire"]=raw.get("fire",False)
    if type(result["fire"]) is not bool:raise ValueError("fire")
    if "tankType" in raw:
        if raw["tankType"] not in load().TANK_TYPES:raise ValueError("tankType")
        result["tankType"]=raw["tankType"]
    return result

class NativeArena:
    def __init__(self,raw_map,spawns,types,seed=0):
        R=load()
        n=len(spawns)
        if n not in (2,4,6) or len(types)!=n:
            raise ValueError("invalid player count")
        if len(raw_map["walls"])>R.MAX_WALLS or not 3<=len(raw_map["outline"])<=R.MAX_OUTLINE:
            raise ValueError("map exceeds native limits")
        self.match=R.LocalMatch(deepcopy(raw_map),deepcopy(spawns),[_idle]*n,
                                list(types),seed=seed,strict_timeout=False)

    @property
    def tick(self):return self.match.S.tick
    @property
    def n(self):return self.match.n
    @property
    def terminal(self):
        S=self.match.S
        return S.tick>=S.maxTick or sum(bool(t.alive) for t in S.tanks[:self.n])<=1

    def clone(self):
        # No Python policies are called in search; the entire native state is copied.
        obj=object.__new__(type(self))
        obj.match=copy(self.match)
        obj.match.S=load().CMatchState.from_buffer_copy(self.match.S)
        obj.match.changes_left=self.match.changes_left[:]
        return obj

    def observation(self,seat):
        return copy_observation(self.match._build_obs_conf(seat))

    def advance(self,actions):
        """One joint action from the same state, followed by up to 4 frames.
        Invalid/missing actions eliminate their seat, matching the documented contract.
        No external clock or agent callbacks in search rollouts.
        """
        if self.terminal:raise RuntimeError("terminal state")
        R=load(); m=self.match; S=m.S; prep=S.tick<60
        pending={}
        for i in range(self.n):
            tk=S.tanks[i]
            if not tk.alive:continue
            try:
                pending[i]=action(actions[i])
            except (KeyError,IndexError,ValueError,TypeError):
                m._eliminate_script(i)
        for i,a in pending.items():
            tk=S.tanks[i]
            if prep and m.changes_left[i] and "tankType" in a:
                req=a["tankType"]
                if req!=R.TYPE_NAMES_ORDER[tk.tankType]:
                    spec=R.TANK_TYPES[req]
                    tk.tankType=R.TYPE_IDX[req]
                    tk.moveSpeed=spec["moveSpeed"]
                    tk.turnSpeed=spec["turnSpeed"]
                    tk.bulletSpeed=spec["bulletSpeed"]
                    tk.maxBullets=spec["maxBullets"]
                    tk.maxHp=tk.hp=spec["maxHp"]
                    m.changes_left[i]-=1
            tk.mv,tk.tn,tk.fire=a["move"],a["turn"],int(a["fire"])
        if not self.terminal:
            R._LIB.step_n_frames(byref(S),4)
        return self.terminal

    def scores(self):
        if not self.terminal:raise RuntimeError("not terminal")
        return self.match.scores()

    def native_state_bytes(self):
        return bytes(self.match.S),tuple(self.match.changes_left)
