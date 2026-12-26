"""Independent Tank Arena reference simulator, NOT certified server parity.
Source: user supplied PYTHON-ARENA(1).md, lines 15-149.
Map/spawns are inputs. Undocumented choices are explicit in ENVIRONMENT.md.
"""
from dataclasses import dataclass, field
from copy import deepcopy
from collections import Counter
import math
import random

HZ=60
DT=1/HZ
END=7200
TYPES={
    # move speed, bullet speed, bullet diameter, capacity, hp
    "cruiser":(120,180,10,6,4), "scout":(165,205,10,5,3),
    "sniper":(105,225,10,4,4), "barrage":(105,180,10,8,4),
    "heavy":(96,180,13,5,5), "assault":(125,215,10,5,3),
}
NAMES=dict(zip(TYPES,("巡航型","轻骑型","狙击型","弹幕型","重装型","突击型")))
COLORS=dict(zip(TYPES,("green","blue","purple","yellow","red","orange")))
EPS=1e-7

def dot(a,b): return a[0]*b[0]+a[1]*b[1]
def sub(a,b): return (a[0]-b[0],a[1]-b[1])
def add(a,b): return (a[0]+b[0],a[1]+b[1])
def mul(a,s): return (a[0]*s,a[1]*s)
def norm(a): return math.hypot(*a)
def unit(a):
    d=norm(a)
    return mul(a,1/d) if d>EPS else (1.,0.)
def closest(p,a,b):
    v=sub(b,a); d=dot(v,v)
    return add(a,mul(v,max(0,min(1,dot(sub(p,a),v)/d)))) if d>EPS else a
def point(p):
    return (float(p["x"]),float(p["y"])) if isinstance(p,dict) else tuple(map(float,p))
def inside(p,poly):
    if not poly: return False
    signs=[]
    for a,b in zip(poly,poly[1:]+poly[:1]):
        v=sub(b,a); w=sub(p,a)
        signs.append(v[0]*w[1]-v[1]*w[0])
    return not (min(signs)<-EPS and max(signs)>EPS)

def scale_at(tick):
    s=math.sqrt(.1)
    t=tick/HZ
    if t<=20:return 1.
    if t<90:return 1-(1-s)*(t-20)/70
    if t<=110:return s
    return max(0,s*(120-t)/10)

def outside_damage(consecutive_ticks):
    return int(consecutive_ticks>0 and (consecutive_ticks-1)%60==0)

def circle_hit(p,v,c,r):
    q=sub(p,c); a=dot(v,v); b=dot(q,v); k=dot(q,q)-r*r
    if k<=0:
        n=unit(q)
        return (0.,n) if dot(v,n)<0 else None
    disc=b*b-a*k
    if a<EPS or disc<0:return None
    t=(-b-math.sqrt(disc))/a
    if 0<=t<=1:
        return t,unit(sub(add(p,mul(v,t)),c))
    return None

def wall_hit(p,v,a,b,r):
    """Swept disk vs segment capsule; analytic sides and endpoints."""
    e=sub(b,a); length=norm(e)
    hits=[h for c in (a,b) if (h:=circle_hit(p,v,c,r)) is not None]
    if length>EPS:
        u=mul(e,1/length); n=(-u[1],u[0]); q=sub(p,a)
        for sign in (-1,1):
            normal=mul(n,sign); distance=dot(q,normal); speed=dot(v,normal)
            if speed>=-EPS:continue
            t=(r-distance)/speed
            if -EPS<=t<=1 and 0<=dot(add(q,mul(v,max(t,0))),u)<=length:
                hits.append((max(t,0),normal))
    return min(hits,key=lambda h:h[0]) if hits else None

def validate_action(raw):
    if not isinstance(raw,dict):raise ValueError("action must be dict")
    a={}
    for key in ("move","turn"):
        x=raw.get(key,0)
        if type(x) not in (int,float) or not math.isfinite(x) or not -1<=x<=1:
            raise ValueError(key)
        a[key]=float(x)
    a["fire"]=raw.get("fire",False)
    if type(a["fire"]) is not bool:raise ValueError("fire")
    if "tankType" in raw:
        t=raw["tankType"]
        if not isinstance(t,str) or t not in TYPES:raise ValueError("tankType")
        a["tankType"]=t
    return a

@dataclass
class Tank:
    id: object
    x: float
    y: float
    angle: float
    tank_type: str="assault"
    hp: int=0
    alive: bool=True
    outside: int=0
    contact: int=0
    changes: int=1
    bonus: int=0
    last_fire: int=-100
    kills: int=0
    death_tick: int|None=None
    death_ammo: int|None=None
    def __post_init__(self):
        if self.hp==0 and self.alive:self.hp=self.stats[4]
    @property
    def stats(self):return TYPES[self.tank_type]
    @property
    def capacity(self):return self.stats[3]+self.bonus
    @property
    def pos(self):return (self.x,self.y)
    @pos.setter
    def pos(self,p):self.x,self.y=p
    def switch(self,t):
        if self.changes and t!=self.tank_type:
            self.tank_type=t;self.hp=self.stats[4];self.changes-=1

@dataclass
class Bullet:
    owner: object
    tank_type: str
    pos: tuple
    vel: tuple
    age: int=0
    bounces: int=0
    @property
    def radius(self):return TYPES[self.tank_type][2]/2

class Arena:
    def __init__(self,map_data,players,seed=0,muzzle_offset=22.,cooldown_ticks=10):
        self.map=deepcopy(map_data)
        self.outline=[point(p) for p in self.map["outline"]]
        if len(self.outline)<3:raise ValueError("outline required")
        self.walls=[((w["x1"],w["y1"]),(w["x2"],w["y2"])) for w in self.map["walls"]]
        # Always enforce outer boundary, even when not duplicated in wall data.
        for a,b in zip(self.outline,self.outline[1:]+self.outline[:1]):
            if (a,b) not in self.walls and (b,a) not in self.walls:self.walls.append((a,b))
        self.center=(sum(p[0] for p in self.outline)/len(self.outline),sum(p[1] for p in self.outline)/len(self.outline))
        self.players=[deepcopy(t) for t in players]
        if len(self.players) not in (2,4,6) or len({p.id for p in self.players})!=len(self.players):raise ValueError("player count/IDs")
        self.seed=seed;self.rng=random.Random(seed)
        self.muzzle_offset=muzzle_offset;self.cooldown_ticks=cooldown_ticks
        self.tick=0;self.bullets=[];self.claimed=None;self.events=[]
    def clone(self):return deepcopy(self)
    @property
    def done(self):return self.tick>=END or sum(p.alive for p in self.players)<=1
    @property
    def zone(self):
        s=scale_at(self.tick)
        return [add(self.center,mul(sub(p,self.center),s)) for p in self.outline]
    def is_inside(self,pos):
        return self.tick<END and inside(pos,self.zone)
    def ammo(self,p):
        return p.capacity-sum(b.owner==p.id for b in self.bullets)
    def _move(self,p,action):
        speed=p.stats[0];p.angle=(p.angle+action["turn"]*3*speed/120*DT)%(2*math.pi)
        v=(math.cos(p.angle)*action["move"]*speed*DT,math.sin(p.angle)*action["move"]*speed*DT)
        for _ in range(4):
            hits=[h for a,b in self.walls if (h:=wall_hit(p.pos,v,a,b,16)) is not None]
            if not hits:p.pos=add(p.pos,v);break
            t,n=min(hits,key=lambda h:h[0]);p.pos=add(p.pos,mul(v,max(0,t-EPS)))
            v=mul(v,1-t);v=sub(v,mul(n,min(0,dot(v,n))))
            if norm(v)<EPS:break
    def _resolve_tanks(self):
        alive=[p for p in self.players if p.alive]
        # Iterative equal separation; server's solver iteration/order unpublished.
        for _ in range(4):
            for i,a in enumerate(alive):
                for b in alive[i+1:]:
                    d=sub(b.pos,a.pos);l=norm(d)
                    if l<32-EPS:
                        push=mul(unit(d),(32-l)/2)
                        a.pos=sub(a.pos,push);b.pos=add(b.pos,push)
            for p in alive:
                for a,b in self.walls:
                    q=closest(p.pos,a,b);d=sub(p.pos,q);l=norm(d)
                    if l<16-EPS:p.pos=add(q,mul(unit(d),16+EPS))
    def _fire(self,p):
        if self.tick-p.last_fire<self.cooldown_ticks or self.ammo(p)<=0:return
        u=(math.cos(p.angle),math.sin(p.angle))
        self.bullets.append(Bullet(p.id,p.tank_type,add(p.pos,mul(u,self.muzzle_offset)),mul(u,p.stats[1])))
        p.last_fire=self.tick
    def _bullet(self,b,zone):
        b.age+=1
        if b.age>600:return False,None
        v=mul(b.vel,DT)
        storm=self.tick>=1200 and scale_at(self.tick)>0
        if storm and inside(b.pos,zone):
            radius=min(norm(sub(self.center,closest(self.center,a,c))) for a,c in zip(zone,zone[1:]+zone[:1]))
            if radius<b.radius:return False,None
        walls=self.walls+list(zip(zone,zone[1:]+zone[:1])) if storm else self.walls
        for _ in range(8):
            hits=[]
            for a,c in walls:
                h=wall_hit(b.pos,v,a,c,b.radius)
                if h is not None:hits.append((h[0],0,h[1]))
            for p in self.players:
                if not p.alive or (p.id==b.owner and b.bounces==0 and b.age<15):continue
                if storm and inside(p.pos,zone)!=inside(b.pos,zone):continue
                # A projectile already overlapping a tank is an immediate hit.
                h=(0.,None) if norm(sub(b.pos,p.pos))<=16+b.radius else circle_hit(b.pos,v,p.pos,16+b.radius)
                if h is not None:hits.append((h[0],1,p.id))
            if not hits:b.pos=add(b.pos,v);return b.age<600,None
            t,kind,data=min(hits,key=lambda h:(h[0],h[1]))
            b.pos=add(b.pos,mul(v,t))
            if kind==1:return False,data
            b.bounces+=1
            cap={"sniper":3,"assault":4}.get(b.tank_type)
            if cap is not None and b.bounces>=cap:return False,None
            b.vel=sub(b.vel,mul(data,2*dot(b.vel,data)))
            v=mul(sub(v,mul(data,2*dot(v,data))),1-t)
            b.pos=add(b.pos,mul(data,EPS*10))
            if norm(v)<EPS:return b.age<600,None
        return False,None # numerical guard; parity blocker for degenerate geometry
    def _eliminate(self,p):
        p.alive=False;p.death_tick=self.tick;p.death_ammo=self.ammo(p)
        self.events.append(dict(type="elimination",tick=self.tick,id=p.id,remainingAmmo=p.death_ammo))
    def _frame(self,actions):
        self.tick+=1
        if self.tick<=60:return
        for p in self.players:
            if p.alive:self._move(p,actions[p.id])
        self._resolve_tanks()
        for p in self.players:
            if p.alive and actions[p.id]["fire"]:self._fire(p)
        damage=Counter();kill_owner={};kept=[];zone=self.zone
        by_id={p.id:p for p in self.players}
        for b in self.bullets:
            keep,target=self._bullet(b,zone)
            if keep:kept.append(b)
            if target is not None:
                damage[target]+=1
                if damage[target]==by_id[target].hp:kill_owner[target]=b.owner
        self.bullets=kept
        for p in self.players:
            if not p.alive:continue
            p.hp-=damage[p.id]
            p.outside=p.outside+1 if not self.is_inside(p.pos) else 0
            p.hp-=outside_damage(p.outside)
        for p in self.players:
            if p.alive and p.hp<=0:self._eliminate(p)
        for target,owner in kill_owner.items():
            if target==owner:continue
            shooter=by_id[owner];shooter.kills+=1
            if shooter.alive:
                shooter.hp+=1
                self.events.append(dict(type="kill_reward",tick=self.tick,id=owner))
        if self.claimed is None:
            eligible=[]
            for p in self.players:
                if not p.alive:continue
                d=norm(sub(p.pos,self.center));p.contact=p.contact+1 if d<=20 else 0
                if p.contact>=30:eligible.append((d,p))
            if eligible:
                nearest=min(d for d,p in eligible)
                p=self.rng.choice([p for d,p in eligible if abs(d-nearest)<EPS])
                p.bonus+=1;self.claimed=p.id
                self.events.append(dict(type="capacity_pickup",tick=self.tick,id=p.id))
    def step(self,actions):
        """Simultaneous actions, then up to four physics ticks. No policy calls inside."""
        if self.done:raise RuntimeError("game ended")
        normalized={}
        for p in self.players:
            if not p.alive:continue
            try:normalized[p.id]=validate_action(actions[p.id])
            except (ValueError,KeyError):self._eliminate(p);continue
            if self.tick<60 and "tankType" in normalized[p.id]:
                p.switch(normalized[p.id]["tankType"])
        for _ in range(4):
            if self.done:break
            self._frame(normalized)
        return self.done
    def public_player(self,p):
        m,bs,_,_,hp=p.stats
        return dict(id=p.id,x=p.x,y=p.y,angle=p.angle,alive=p.alive,
          color=COLORS[p.tank_type],outsideSeconds=p.outside/HZ,tankType=p.tank_type,
          typeName=NAMES[p.tank_type],hp=p.hp,maxHp=hp,moveSpeed=m,turnSpeed=3*m/120,
          bulletSpeed=bs,maxBullets=p.capacity,canChangeTankType=p.alive and self.tick<60 and p.changes>0,
          tankTypeChangesRemaining=p.changes if self.tick<60 else 0)
    def observe(self,player_id):
        p=next(p for p in self.players if p.id==player_id)
        me=self.public_player(p);me["capacityPickupContactTicks"]=p.contact
        poly=self.zone;scale=scale_at(self.tick)
        radius=min(norm(sub(self.center,closest(self.center,a,b))) for a,b in zip(poly,poly[1:]+poly[:1]))
        phase="waiting" if self.tick<1200 else "shrinking" if self.tick<5400 else "holding" if self.tick<6600 else "closing" if self.tick<7200 else "collapsed"
        return dict(tick=self.tick,time=self.tick/HZ,dt=4/HZ,phase="preparation" if self.tick<60 else "battle",
          preparationSecondsRemaining=max(0,60-self.tick)/HZ,self=me,
          players=[self.public_player(q) for q in self.players],map=deepcopy(self.map),
          bullets=[dict(x=b.pos[0],y=b.pos[1],vx=b.vel[0],vy=b.vel[1],ownerId=b.owner,
                        age=b.age/HZ,color=COLORS[b.tank_type],tankType=b.tank_type) for b in self.bullets],
          capacityPickup=dict(x=self.center[0],y=self.center[1],radius=12,available=self.claimed is None,claimedBy=self.claimed,holdTicks=30),
          zone=dict(outline=[dict(x=x,y=y) for x,y in poly],radius=radius,cx=self.center[0],cy=self.center[1],
                    scale=scale,areaRatio=scale**2,active=self.tick>=1200,shrinking=phase in ("shrinking","closing"),
                    phase=phase,startSeconds=20,holdStartSeconds=90,holdEndSeconds=110,endSeconds=120,
                    holdAreaRatio=.1,finalAreaRatio=0,damagePerSecond=1,reflectBullets=True),
          rules=dict(tankType=p.tank_type,moveSpeed=me["moveSpeed"],turnSpeed=me["turnSpeed"],
                     bulletSpeed=me["bulletSpeed"],maxBullets=p.capacity,maxHp=me["maxHp"],
                     preparationSeconds=1,tankTypeChangeWindowSeconds=1,maxTankTypeChanges=1,capacityPickupContactDistance=20))
    def standings(self):
        if not self.done:raise RuntimeError("not terminal")
        def key(p):
            return (int(p.alive),p.death_tick if not p.alive else self.tick,p.kills,p.death_ammo if not p.alive else self.ammo(p))
        n=len(self.players)
        return {p.id:dict(rank=1+sum(key(q)>key(p) for q in self.players),
          score=100*sum(1 if key(q)<key(p) else .5 if key(q)==key(p) else 0 for q in self.players if q.id!=p.id)/(n-1),
          kills=p.kills,remainingAmmo=p.death_ammo if not p.alive else self.ammo(p)) for p in self.players}
