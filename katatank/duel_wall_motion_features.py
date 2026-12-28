"""Optional 2P wall-resolved own motion features, source-derived geometry only.
Does not model other tank pushes, firing, damage, future enemy responses, or
safe fire eligibility. Encodes wall-only deterministic first movement stage.
20 existing unused 2P raster planes + 4 local wall facts; original shape.
"""
import math
TR=16.
MOVES=tuple((m,t) for m in (-1.,1.) for t in (-1.,-.5,0.,.5,1.))
def walls_from(obs):
    w=tuple(tuple(float(q[k]) for k in ('x1','y1','x2','y2')) for q in obs['map']['walls'])
    if not w or not all(math.isfinite(v) for row in w for v in row):raise ValueError('wall-motion finite geometry')
    return w
def project(x,y,walls):
    # Original referee.c resolve_tank: ordered wall list, 4 passes, exact
    # endpoint clamping, 16-unit hull radius and degenerate normal fallback.
    for _ in range(4):
        moved=False
        for x1,y1,x2,y2 in walls:
            dx,dy=x2-x1,y2-y1
            if (x<x1-TR and x<x2-TR) or (y<y1-TR and y<y2-TR) or (x>x1+TR and x>x2+TR) or (y>y1+TR and y>y2+TR):continue
            ls=dx*dx+dy*dy;t=((x-x1)*dx+(y-y1)*dy)/ls if ls>0 else 0.
            t=max(0.,min(1.,t));ex=x-(x1+t*dx);ey=y-(y1+t*dy);d2=ex*ex+ey*ey
            if d2>=TR*TR:continue
            d=math.sqrt(d2)
            if d<1e-12:
                ln=math.hypot(dx,dy)
                if ln<1e-12:ln=1.
                x+=(-dy/ln)*TR;y+=(dx/ln)*TR
            else:
                k=(TR-d)/d;x+=ex*k;y+=ey*k
            moved=True
        if not moved:break
    return x,y
def pose4(obs,move,turn):
    # The only admitted action tuple is a genuine fixed discrete action.
    if move not in (-1.,0.,1.) or turn not in (-1.,-.5,0.,.5,1.):raise ValueError('wall-motion action')
    me=obs['self'];walls=walls_from(obs)
    x,y,a,v,t=(float(me[k]) for k in ('x','y','angle','moveSpeed','turnSpeed'))
    if not all(math.isfinite(z) for z in (x,y,a,v,t)) or v<=0 or t<=0:raise ValueError('wall-motion pose')
    if obs['phase']!='battle':return x,y,a
    for _ in range(4):
        a+=turn*t*(1./60.)
        if move:
            dist=move*v*(1./60.);x+=math.cos(a)*dist;y+=math.sin(a)*dist
        x,y=project(x,y,walls)
    return x,y,a
def closest(x,y,walls):
    result=[]
    for i,(x1,y1,x2,y2) in enumerate(walls):
        dx,dy=x2-x1,y2-y1;ls=dx*dx+dy*dy
        t=max(0.,min(1.,((x-x1)*dx+(y-y1)*dy)/ls)) if ls>0 else 0.
        ex=x-(x1+t*dx);ey=y-(y1+t*dy);d=math.hypot(ex,ey)
        result.append((d,i,ex/max(d,1e-12),ey/max(d,1e-12)))
    return min(result)
def insert(obs,sp,cell):
    import numpy as np
    if len(obs['players'])!=2 or sp.shape!=(40,19,19) or not isinstance(cell,(int,np.integer)) or not 0<=cell<361:raise ValueError('wall-motion 2P only')
    if np.any(sp[16:]):raise ValueError('wall-motion target planes must be unused')
    me=obs['self'];x,y,a,v=(float(me[k]) for k in ('x','y','angle','moveSpeed'))
    ca,sa=math.cos(a),math.sin(a);scale=max(v*4/60.,1.)
    def own(dx,dy):return (ca*dx+sa*dy,ca*dy-sa*dx)
    iy,ix=divmod(int(cell),19);out=sp.copy()
    for j,(m,t) in enumerate(MOVES):
        xx,yy,_=pose4(obs,m,t)
        out[16+2*j:18+2*j,iy,ix]=np.array(own(xx-x,yy-y))/scale
    d,_,nx,ny=closest(x,y,walls_from(obs));u,v=own(nx,ny)
    out[36:40,iy,ix]=[(d-TR)/128.,u,v,1.]
    if not np.isfinite(out).all():raise ValueError('wall-motion finite projection')
    return out
