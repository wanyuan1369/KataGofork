"""Experimental tank-specific raster and global features.
The exact referee state is kept separately for physics/search; rasterization
is lossy. This is NOT the Go feature schema or an official action restriction.
"""
import math,os
from contextvars import ContextVar
from contextlib import contextmanager
import marshal
import numpy as np
from katatank.contract import BATTLE_ACTIONS,TANK_TYPES,legal_actions

FEATURE_PROFILE=os.environ.get("KATATANK_FEATURE_PROFILE","v1")
if FEATURE_PROFILE not in ("v1","subcell-v2","subcell-v2-pickup128","egocentric-v1","wall-motion-v1","action-geometry-v1"):raise ValueError("unknown feature profile")
FEATURE_SCHEMA={"v1":"katatank-public-observation-v1","subcell-v2":"katatank-public-subcell-v2","subcell-v2-pickup128":"katatank-public-subcell-v2-pickup128-v1","egocentric-v1":"katatank-public-egocentric19-v1","wall-motion-v1":"katatank-public-wall-motion-v1","action-geometry-v1":"katatank-public-action-geometry-v1"}[FEATURE_PROFILE]
POS_LEN=19
SPATIAL=4+6*6
TANK_FIELDS=21
GLOBAL=16+6*TANK_FIELDS+1 # reserved neutral Go score-parity input (last column)
ACTIONS=tuple([{}]+[{"tankType":t} for t in TANK_TYPES]+[
    dict(move=m,turn=t,fire=f) for m,t,f in BATTLE_ACTIONS])
ACTION_COUNT=len(ACTIONS)
def action_id(a,prep):
    from katatank.native_arena import action
    a=action(a)
    if prep:return 1+TANK_TYPES.index(a["tankType"]) if "tankType" in a else 0
    return 7+BATTLE_ACTIONS.index((a["move"],a["turn"],a["fire"]))

def zone_scale(s):
    t=s.tick/60.
    if t<=s.stormStart:return 1.
    if t<=s.holdS:return 1.+(s.holdScale-1.)*(t-s.stormStart)/(s.holdS-s.stormStart)
    if t<=s.holdE:return s.holdScale
    if t<s.stormEnd:return s.holdScale+(s.finalScale-s.holdScale)*(t-s.holdE)/(s.stormEnd-s.holdE)
    return s.finalScale

def _encode_legacy_public(obs,configuration,fire_cache=None,*,feature_profile):
    """Only documented public state. No native state, inference of hidden
    cooldown, kill/elim history, bullet bounces or opponent pickup progress.
    Retain established projection shapes; unobservable slots are neutral zero.
    """
    players=obs["players"];n=len(players)
    if n not in (2,4,6):raise ValueError("player count")
    ids=[p["id"] for p in players];me=obs["self"]
    if len(set(ids))!=n or me["id"] not in ids:raise ValueError("player identity")
    seat=ids.index(me["id"])
    if configuration["playerId"]!=me["id"]:raise ValueError("configuration seat mismatch")
    if configuration["physicsHz"]!=60 or configuration["decisionHz"]!=15:raise ValueError("unsupported timing")
    mp=obs["map"];zone=obs["zone"];pickup=obs["capacityPickup"]
    width,height=float(mp["width"]),float(mp["height"]);size=max(width,height)
    cx,cy=float(zone["cx"]),float(zone["cy"])
    if min(width,height)<=0 or not all(math.isfinite(v) for v in (width,height,cx,cy)):raise ValueError("map dimensions")
    cell=size/POS_LEN
    x,y=np.meshgrid((np.arange(POS_LEN)+.5)*cell,(np.arange(POS_LEN)+.5)*cell)
    outline=mp["outline"]
    if len(outline)<3:raise ValueError("map outline")
    edges=[]
    for i,p in enumerate(outline):
        q=outline[(i+1)%len(outline)]
        ax,ay=float(p["x"]),float(p["y"]);dx=float(q["x"])-ax;dy=float(q["y"])-ay
        norm=math.hypot(dx,dy)
        if norm<=0 or not math.isfinite(norm):raise ValueError("degenerate outline")
        nx,ny=-dy/norm,dx/norm
        h=(cx-ax)*nx+(cy-ay)*ny
        if h<0:nx,ny,h=-nx,-ny,-h
        if not h>0 or not math.isfinite(h):raise ValueError("invalid zone center")
        edges.append((ax,ay,nx,ny,h))
    def inside(scale):
        if scale<=0:return np.zeros_like(x,dtype=bool)
        mask=np.ones_like(x,dtype=bool)
        for ax,ay,nx,ny,_ in edges:
            mask &= (x-(cx+(ax-cx)*scale))*nx+(y-(cy+(ay-cy)*scale))*ny>0
        return mask
    mask=inside(1.)
    if not mask.any():raise ValueError("empty map mask")
    sp=np.zeros((SPATIAL,POS_LEN,POS_LEN),np.float32)
    scale=float(zone["scale"])
    if not math.isfinite(scale) or not 0<=scale<=1:raise ValueError("zone scale")
    sp[0]=mask;sp[2]=inside(scale)&mask
    for w in mp["walls"]:
        ax,ay=float(w["x1"]),float(w["y1"]);dx=float(w["x2"])-ax;dy=float(w["y2"])-ay
        t=np.clip(((x-ax)*dx+(y-ay)*dy)/max(dx*dx+dy*dy,1e-12),0,1)
        sp[1]=np.maximum(sp[1],((x-ax-t*dx)**2+(y-ay-t*dy)**2<=cell*cell/2)&mask)
    def valid_cell(px,py):
        iy=min(POS_LEN-1,max(0,int(py/cell)));ix=min(POS_LEN-1,max(0,int(px/cell)))
        if mask[iy,ix]:return iy,ix
        return np.unravel_index(np.argmin(np.where(mask,(x-px)**2+(y-py)**2,np.inf)),mask.shape)
    if pickup["available"]:
        iy,ix=valid_cell(pickup["x"],pickup["y"]);sp[3,iy,ix]=1
    by_owner={p:[] for p in ids}
    for bullet in obs["bullets"]:
        if bullet["ownerId"] not in by_owner:raise ValueError("unknown bullet owner")
        by_owner[bullet["ownerId"]].append(bullet)
    glob=np.zeros(GLOBAL,np.float32)
    glob[:16]=[obs["tick"]/7200,configuration["maxSeconds"]/120,width/1728,height/1728,cx/size,cy/size,
        min(e[4] for e in edges)/size,zone["startSeconds"]/120,zone["holdStartSeconds"]/120,
        zone["holdEndSeconds"]/120,zone["endSeconds"]/120,math.sqrt(zone["holdAreaRatio"]),math.sqrt(zone["finalAreaRatio"]),
        float(pickup["available"]),obs["rules"]["capacityPickupContactDistance"],n/6]
    for j in range(n):
        t=players[(seat+j)%n];base=16+j*TANK_FIELDS;bullets=by_owner[t["id"]]
        contact=me["capacityPickupContactTicks"]/60 if j==0 else 0.
        glob[base:base+TANK_FIELDS]=[float(t["alive"]),t["x"]/size,t["y"]/size,math.cos(t["angle"]),math.sin(t["angle"]),
            t["hp"]/10,t["maxHp"]/10,t["moveSpeed"]/200,t["turnSpeed"]/5,t["bulletSpeed"]/250,t["maxBullets"]/20,
            len(bullets)/20,0.,t["outsideSeconds"]/120,contact,0.,0.,0.,TANK_TYPES.index(t["tankType"])/5,
            t["tankTypeChangesRemaining"],1.]
        b=4+j*6
        if t["alive"]:
            iy,ix=valid_cell(t["x"],t["y"]);sp[b,iy,ix]=1
        for bullet in bullets:
            iy,ix=valid_cell(bullet["x"],bullet["y"])
            sp[b+1,iy,ix]+=1/20;sp[b+2,iy,ix]+=bullet["vx"]/250
            sp[b+3,iy,ix]+=bullet["vy"]/250;sp[b+4,iy,ix]+=bullet["age"]/10
        # b+5 (private bounce count) intentionally zero.
    prep=obs["phase"]=="preparation"
    legal=np.zeros(ACTION_COUNT,dtype=bool)
    terminal=obs["tick"]>=configuration["maxSeconds"]*configuration["physicsHz"] or sum(bool(p["alive"]) for p in players)<=1
    if not terminal:
        from katatank.duel_safe_fire import profile,contact,allowed
        guarded=profile()!='unrestricted' and n==2 and not prep
        use_wide=guarded and profile() in ('forward-contact-2p-v2','locked-flight-2p-v3')
        locked=guarded and profile()=='locked-flight-2p-v3';live_own=locked and any(b['ownerId']==me['id'] for b in obs['bullets'])
        short_ids=None;cached_long=None
        if use_wide:
            if fire_cache is not None and not live_own:
                short_ids,cached_long=fire_cache.bundle(obs,configuration,locked)
            else:
                from katatank.duel_forward_cert import certifier
                gate=certifier(obs,configuration)
        if locked and not live_own:
            from katatank.duel_flight_oracle import full_flight
            extra=(cached_long if cached_long is not None else full_flight(obs,configuration))[0]
        else:extra=False
        cert=contact(obs,configuration) if guarded and not use_wide else False
        for a in legal_actions(obs):
            if live_own and (a.get('move',0)!=0 or a.get('fire',False)):continue
            if not guarded or not a.get("fire",False) or ((ACTIONS.index(a) in short_ids if short_ids is not None else gate(a)) if use_wide else allowed(a,cert)) or (extra and not a['move'] and not a['turn']):legal[ACTIONS.index(a)]=True
    if feature_profile in ("subcell-v2","subcell-v2-pickup128"):
        from katatank.duel_subcell_features import augment
        glob=augment(obs,glob)
    if feature_profile=="subcell-v2-pickup128":
        # C referee compares pickup contact with hypot(x-pickupX,y-pickupY).
        # Use the existing subcell public relative-distance scale 128.
        # New schema is deliberately incompatible with legacy checkpoints.
        glob[14] /= 128.
    iy,ix=valid_cell(me["x"],me["y"])
    if not np.isfinite(glob).all() or not np.isfinite(sp).all():raise ValueError("nonfinite public features")
    return sp,glob,legal,iy*POS_LEN+ix,prep

def encode_subcell_v2_reference(obs,configuration,fire_cache=None):
    """Fixed legacy world projection for offline migration verification only."""
    return _encode_legacy_public(obs,configuration,fire_cache,feature_profile="subcell-v2")

def encode_public(obs,configuration,fire_cache=None):
    if FEATURE_PROFILE=="action-geometry-v1":
        if len(obs["players"])!=2:raise ValueError("action geometry schema is 2P only")
        sp,g,l,cell,prep=encode_subcell_v2_reference(obs,configuration,fire_cache)
        from katatank.duel_action_geometry_features import insert
        return insert(obs,sp,cell),g,l,cell,prep
    if FEATURE_PROFILE=="wall-motion-v1":
        if len(obs["players"])!=2:raise ValueError("wall-motion schema is 2P only")
        sp,g,l,cell,prep=encode_subcell_v2_reference(obs,configuration,fire_cache)
        from katatank.duel_wall_motion_features import insert
        return insert(obs,sp,cell),g,l,cell,prep
    if FEATURE_PROFILE=="egocentric-v1":
        if len(obs["players"])!=2:raise ValueError("egocentric schema is 2P only")
        # Keep actual untransformed public legal mask and legacy global vector.
        _,g,l,_,prep=encode_subcell_v2_reference(obs,configuration,fire_cache)
        from katatank.duel_egocentric_features import ego_spatial
        sp,cell=ego_spatial(obs,configuration)
        return sp,g,l,cell,prep
    return _encode_legacy_public(obs,configuration,fire_cache,feature_profile=FEATURE_PROFILE)

# Opt-in, scoped only to one offline teacher root. Exact primitive public
# observation/configuration key (not hash-only), feature profile, current
# safety profile and terminal override. Fresh arrays returned on every call.
# No hidden state is a policy input or cache key; no cross-root reuse.
_root_encode_cache=ContextVar("kt_root_encode_cache",default=None)

@contextmanager
def root_encode_cache(enabled):
    if type(enabled)!=bool:raise ValueError("explicit cache mode")
    if _root_encode_cache.get() is not None:raise RuntimeError("nested cache scope")
    scope={"entries":{},"hits":0,"misses":0} if enabled else None
    token=_root_encode_cache.set(scope)
    try:yield scope
    finally:
        if scope is not None:scope["entries"].clear()
        _root_encode_cache.reset(token)

def encode(arena,seat):
    if not 0<=seat<arena.n:raise ValueError("seat")
    obs,conf=arena.observation(seat)
    store=_root_encode_cache.get()
    if store is not None:
        from katatank.duel_safe_fire import profile
        key=(FEATURE_PROFILE,profile(),bool(arena.terminal),marshal.dumps([obs,conf],2))
        if key in store["entries"]:
            store["hits"]+=1
            sp,g,l,cell,prep=store["entries"][key]
            return sp.copy(),g.copy(),l.copy(),cell,prep
        store["misses"]+=1
    sp,g,l,cell,prep=encode_public(obs,conf)
    if arena.terminal:l[:]=False
    if store is not None:
        saved=(sp.copy(),g.copy(),l.copy(),cell,prep)
        for x in saved[:3]:x.flags.writeable=False
        store["entries"][key]=saved
    return sp,g,l,cell,prep
