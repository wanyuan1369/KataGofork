"""Explicit 2P public static geometry features; no predicted enemy, no shot gate.
15 original nonfire commands -> four-frame wall-only projected muzzle
start/full-frame endpoint clearance relative to CURRENT enemy center.
These are proximity descriptors, not collision guarantees or opponent forecasts.
"""
import math
from katatank.duel_wall_motion_features import pose4,project,closest
from katatank.duel_forward_cert import clipdist
MOVES=tuple((m,t) for m in (-1.,0.,1.) for t in (-1.,-.5,0.,.5,1.))
SCALE=128.
def static_gap(x,y,a,me,enemy):
    ux,uy=math.cos(a),math.sin(a);dx,dy=enemy['x']-x,enemy['y']-y
    # Static endpoint distances, as defined, not even an exhaustive swept segment.
    return min(math.hypot(dx-ux*l,dy-uy*l) for l in (38.,38.+me['bulletSpeed']/60.))-(16.+(6.5 if me['tankType']=='heavy' else 5.))
def wall_list(obs):
    w=tuple(tuple(float(q[k]) for k in ('x1','y1','x2','y2')) for q in obs['map']['walls'])
    if not all(math.isfinite(v) for row in w for v in row):raise ValueError('finite walls')
    return w
def pose_steps(obs,pair):
    if pair not in MOVES:raise ValueError('original nonfire action')
    me=obs['self'];w=wall_list(obs);x,y,a,v,t=(float(me[k]) for k in ('x','y','angle','moveSpeed','turnSpeed'));m,tr=pair
    steps=[]
    for _ in range(4):
        a+=tr*t*(1./60.)
        if m:
            dist=m*v*(1./60.);x+=math.cos(a)*dist;y+=math.sin(a)*dist
        x,y=project(x,y,w);steps.append((x,y,a))
    if w:assert steps[-1]==pose4(obs,m,tr)
    return steps
def facts(obs):
    me=obs['self'];enemy=next(q for q in obs['players'] if q['id']!=me['id'])
    x,y,a=(float(me[k]) for k in ('x','y','angle'));w=wall_list(obs)
    if not all(math.isfinite(float(q[k])) for q in (me,enemy) for k in ('x','y','angle','moveSpeed','turnSpeed','bulletSpeed')):raise ValueError('finite action geometry')
    poses=[pose_steps(obs,p)[-1] for p in MOVES]
    gaps=[static_gap(*p,me,enemy) for p in poses]
    bearing=math.remainder(math.atan2(enemy['y']-y,enemy['x']-x)-a,math.tau)
    if w:
        d,_,nx,ny=closest(x,y,w);ca,sa=math.cos(a),math.sin(a);ewall=closest(enemy['x'],enemy['y'],w)[0]
        line=min(clipdist((x,y),(enemy['x'],enemy['y']),*wall) for wall in w)
        wall_extra=[(d-16.)/SCALE,ca*nx+sa*ny,ca*ny-sa*nx,(ewall-16.)/SCALE,line/SCALE,1.]
    else:
        # Empty wall list is valid original C geometry. Zero wall descriptors,
        # negative presence sentinel (prep is all zero), never invent borders.
        wall_extra=[0.,0.,0.,0.,0.,-1.]
    extra=[static_gap(x,y,a,me,enemy)/SCALE,math.sin(bearing),math.cos(bearing)]+wall_extra
    return poses,gaps,extra
def insert(obs,sp,cell):
    import numpy as np
    if len(obs['players'])!=2 or sp.shape!=(40,19,19) or not isinstance(cell,(int,np.integer)) or not 0<=cell<361:raise ValueError('action geometry 2P only')
    if np.any(sp[16:]):raise ValueError('geometry planes must be unused')
    out=sp.copy()
    if obs['phase']!='battle':return out
    poses,gaps,extra=facts(obs);iy,ix=divmod(int(cell),19)
    out[16:40,iy,ix]=np.asarray([x/SCALE for x in gaps]+extra,dtype=np.float32)
    if not np.isfinite(out).all():raise ValueError('finite action geometry')
    return out
