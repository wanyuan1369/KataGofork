"""Experimental tank-specific raster and global features.
The exact referee state is kept separately for physics/search; rasterization
is lossy. This is NOT the Go feature schema or an official action restriction.
"""
import math
import numpy as np
from katatank.contract import BATTLE_ACTIONS,TANK_TYPES,legal_actions
from katatank.native_arena import action

POS_LEN=19
SPATIAL=4+6*6
TANK_FIELDS=21
GLOBAL=16+6*TANK_FIELDS+1 # reserved neutral Go score-parity input (last column)
ACTIONS=tuple([{}]+[{"tankType":t} for t in TANK_TYPES]+[
    dict(move=m,turn=t,fire=f) for m,t,f in BATTLE_ACTIONS])
ACTION_COUNT=len(ACTIONS)
def action_id(a,prep):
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

def encode(arena,seat):
    if not 0<=seat<arena.n:raise ValueError("seat")
    s=arena.match.S; size=max(s.width,s.height)
    cell=size/POS_LEN
    x,y=np.meshgrid((np.arange(POS_LEN)+.5)*cell,(np.arange(POS_LEN)+.5)*cell)
    def inside(scale):
        if scale<=0:return np.zeros_like(x,dtype=bool)
        mask=np.ones_like(x,dtype=bool)
        for e in s.zedges[:s.nOutline]:
            mask &= (x-(s.cx+(e.ax-s.cx)*scale))*e.nx+(y-(s.cy+(e.ay-s.cy)*scale))*e.ny>0
        return mask
    mask=inside(1)
    sp=np.zeros((SPATIAL,POS_LEN,POS_LEN),np.float32)
    sp[0]=mask;sp[2]=inside(zone_scale(s))&mask
    for w in s.walls[:s.nWalls]:
        dx=w.x2-w.x1;dy=w.y2-w.y1
        q=np.clip(((x-w.x1)*dx+(y-w.y1)*dy)/max(dx*dx+dy*dy,1e-12),0,1)
        sp[1]=np.maximum(sp[1],((x-w.x1-q*dx)**2+(y-w.y1-q*dy)**2<=cell*cell/2)&mask)
    def cell_of(px,py):
        return min(POS_LEN-1,max(0,int(py/cell))),min(POS_LEN-1,max(0,int(px/cell)))
    def valid_cell(px,py):
        iy,ix=cell_of(px,py)
        if mask[iy,ix]:return iy,ix
        dist=(x-px)**2+(y-py)**2
        return np.unravel_index(np.argmin(np.where(mask,dist,np.inf)),mask.shape)
    if not mask.any():raise ValueError("empty map mask")
    if s.pickupAvail:
        iy,ix=valid_cell(s.pickupX,s.pickupY);sp[3,iy,ix]=1
    # Own seat first, then cyclic order. No pending opponent commands.
    order=[(seat+i)%arena.n for i in range(arena.n)]
    glob=np.zeros(GLOBAL,np.float32)
    glob[:16]=[s.tick/7200,s.maxTick/7200,s.width/1728,s.height/1728,s.cx/size,s.cy/size,
        s.inrad/size,s.stormStart/120,s.holdS/120,s.holdE/120,s.stormEnd/120,s.holdScale,s.finalScale,
        float(s.pickupAvail),s.pickupContact,arena.n/6]
    for j,i in enumerate(order):
        t=s.tanks[i];base=16+j*TANK_FIELDS
        glob[base:base+TANK_FIELDS]=[float(t.alive),t.x/size,t.y/size,math.cos(t.angle),math.sin(t.angle),
            t.hp/10,t.maxHp/10,t.moveSpeed/200,t.turnSpeed/5,t.bulletSpeed/250,t.maxBullets/20,
            t.inFlight/20,t.cooldown/60,t.outTicks/7200,t.contactAcc/60,t.kills/6,
            t.elimTick/7200,t.ammoAtElim/20,t.tankType/5,arena.match.changes_left[i],1.]
        b=4+j*6
        if t.alive:
            iy,ix=valid_cell(t.x,t.y);sp[b,iy,ix]=1
        for bullet in s.bullets:
            if not bullet.active or bullet.owner!=i:continue
            iy,ix=valid_cell(bullet.x,bullet.y)
            sp[b+1,iy,ix]+=1/20
            sp[b+2,iy,ix]+=bullet.vx/250
            sp[b+3,iy,ix]+=bullet.vy/250
            sp[b+4,iy,ix]+=bullet.age/10
            sp[b+5,iy,ix]+=bullet.bounces/4
    obs,_=arena.observation(seat)
    legal=np.zeros(ACTION_COUNT,dtype=bool)
    if not arena.terminal:
        for a in legal_actions(obs):legal[action_id(a,s.tick<60)]=True
    iy,ix=valid_cell(s.tanks[seat].x,s.tanks[seat].y)
    return sp,glob,legal,iy*POS_LEN+ix,bool(s.tick<60)
