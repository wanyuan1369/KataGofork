"""Public-only 2P centered heading-aligned spatial projection, v1.
No hidden physics, no transformed action legality; all actions/masks stay on
world observation. Original 40x19x19 shape and 143 global input untouched.
A finite raster is lossy: cell intersections preserve full spatial envelope,
co-located sprites aggregate, not an injective representation of a world.
"""
import math
import numpy as np
POS=19;MID=9;CHANNELS=40;EPS=1e-9

def frame(obs):
    me=obs['self'];players=obs['players'];ids=[p['id'] for p in players]
    if len(players)!=2 or len(set(ids))!=2 or me['id'] not in ids:raise ValueError('strict 2P public frame')
    ox,oy,a=map(float,(me['x'],me['y'],me['angle']));c,s=math.cos(a),math.sin(a)
    if not all(map(math.isfinite,(ox,oy,a,c,s))):raise ValueError('finite ego pose')
    def point(x,y):
        dx,dy=float(x)-ox,float(y)-oy
        return c*dx+s*dy,-s*dx+c*dy
    def vector(x,y):return c*float(x)+s*float(y),-s*float(x)+c*float(y)
    mp=obs['map'];world_outline=[(p['x'],p['y']) for p in mp['outline']]
    if len(world_outline)<3:raise ValueError('outline')
    world_walls=[((w['x1'],w['y1']),(w['x2'],w['y2'])) for w in mp['walls']]
    zone=obs['zone'];pickup=obs['capacityPickup'];world_center=(zone['cx'],zone['cy']);world_zone=[(p['x'],p['y']) for p in zone['outline']];world_nodes=[(p['x'],p['y']) for p in mp['nodes']]
    world_points=world_outline+world_zone+world_nodes+[q for w in world_walls for q in w]+[(p['x'],p['y']) for p in players]+[(b['x'],b['y']) for b in obs['bullets']]+[world_center]
    if pickup['available']:world_points.append((pickup['x'],pickup['y']))
    # Rotation-invariant radial envelope about own center. Extreme public
    # points have |local coordinate|<=9 cells, edge margin half a cell.
    radius=max(math.hypot(float(x)-ox,float(y)-oy) for x,y in world_points)
    if not math.isfinite(radius) or radius<=0:raise ValueError('finite positive full envelope')
    cell=radius/MID
    def norm(x,y):
        a,b=point(x,y);return a/cell,b/cell
    outline=np.asarray([norm(*q) for q in world_outline],np.float64);walls=np.asarray([[norm(*a),norm(*b)] for a,b in world_walls],np.float64).reshape(-1,2,2)
    center=np.asarray(norm(*world_center),np.float64);points=np.asarray([norm(*q) for q in world_points],np.float64)
    if not np.isfinite(points).all() or np.max(np.abs(points))>MID+EPS:raise ValueError('full envelope violated')
    return norm,vector,outline,walls,center,cell,radius,points,np.asarray([norm(*p) for p in world_zone],np.float64)

def polygon_cells(polygon):
    """Exact convex polygon/square SAT overlap, inclusive tiny numerical eps.
    Axis-aligned cell squares, normalized units; edges can be partially occupied.
    Convex outline assumption is explicit and checked.
    """
    p=np.asarray(polygon,np.float64);center=p.mean(axis=0);q=np.arange(POS,dtype=float)-MID;x,y=np.meshgrid(q,q)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all():raise ValueError('polygon')
    mask=(x+.5>=p[:,0].min()-EPS)&(x-.5<=p[:,0].max()+EPS)&(y+.5>=p[:,1].min()-EPS)&(y-.5<=p[:,1].max()+EPS)
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        dx,dy=b-a;length=math.hypot(dx,dy)
        if length<=EPS:raise ValueError('degenerate polygon edge')
        n=np.array([-dy,dx])/length
        if (center-a)@n<0:n=-n
        if np.min((p-a)@n)<-EPS:raise ValueError('nonconvex polygon unsupported')
        # SAT against polygon-edge normal, rectangle half extent projected.
        margin=.5*(abs(n[0])+abs(n[1]))
        mask &= (x-a[0])*n[0]+(y-a[1])*n[1]>=-margin-EPS
    return mask

def segment_cells(a,b):
    """Liang-Barsky per cell: inclusive cell/segment intersection, no gaps."""
    q=np.arange(POS,dtype=float)-MID;x,y=np.meshgrid(q,q);lo=np.zeros_like(x);hi=np.ones_like(x);dx,dy=b-a;valid=np.ones_like(x,dtype=bool)
    for ctr,v,d in ((x,a[0],dx),(y,a[1],dy)):
        low=ctr-.5-EPS;high=ctr+.5+EPS
        if abs(d)<=EPS:
            valid&=(v>=low)&(v<=high)
        else:
            t0=(low-v)/d;t1=(high-v)/d;lo=np.maximum(lo,np.minimum(t0,t1));hi=np.minimum(hi,np.maximum(t0,t1))
    return valid&(lo<=hi+EPS)

def cell_index(x,y):
    # Symmetric round-to-nearest even ties; snap numerical half-boundaries
    # before rounding so rotation/reflection do not flip ambiguous cells.
    def one(v):
        if not math.isfinite(v) or abs(v)>MID+EPS:raise ValueError('sprite outside full envelope')
        near=round(v*2)/2
        if abs(v-near)<=EPS:v=near
        j=int(round(v))+MID
        if not 0<=j<POS:raise ValueError('sprite clipping')
        return j
    return one(y),one(x)

def ego_spatial(obs,configuration,*,audit=False):
    me=obs['self'];players=obs['players'];ids=[p['id'] for p in players]
    if configuration['playerId']!=me['id'] or configuration['physicsHz']!=60 or configuration['decisionHz']!=15:raise ValueError('public seat/time contract')
    norm,vec,outline,walls,center,cell,radius,points,zone_outline=frame(obs);sp=np.zeros((CHANNELS,POS,POS),np.float32)
    board=polygon_cells(outline);sp[0]=board
    scale=float(obs['zone']['scale'])
    if not math.isfinite(scale) or not 0<=scale<=1:raise ValueError('zone scale')
    if zone_outline.shape!=outline.shape or np.max(np.abs(zone_outline-(center+(outline-center)*scale)))>EPS:raise ValueError('public zone polygon violates original scaling contract')
    sp[2]=polygon_cells(zone_outline)&board if scale>0 else False
    wallmask=np.zeros((POS,POS),bool);wallcounts=[]
    for a,b in walls:
        w=segment_cells(a,b);wallmask|=w;wallcounts.append(int(w.sum()))
    if any(n==0 for n in wallcounts):raise ValueError('wall vanished')
    sp[1]=wallmask
    pickup=obs['capacityPickup'];outside=0
    def put_index(x,y):
        nonlocal outside
        iy,ix=cell_index(*norm(x,y));outside+=int(not board[iy,ix]);return iy,ix
    if pickup['available']:
        iy,ix=put_index(pickup['x'],pickup['y']);sp[3,iy,ix]=1
    seat=ids.index(me['id']);slots={p['id']:j for j,p in enumerate((players[seat],players[1-seat]))}
    for p in players:
        if p['alive']:
            iy,ix=put_index(p['x'],p['y']);sp[4+slots[p['id']]*6,iy,ix]=1
    for b in obs['bullets']:
        if b['ownerId'] not in slots:raise ValueError('unknown projectile owner')
        k=4+slots[b['ownerId']]*6;iy,ix=put_index(b['x'],b['y']);vx,vy=vec(b['vx'],b['vy'])
        sp[k+1,iy,ix]+=1/20;sp[k+2,iy,ix]+=vx/250;sp[k+3,iy,ix]+=vy/250;sp[k+4,iy,ix]+=float(b['age'])/10
    if not np.isfinite(sp).all() or not board[MID,MID] or (me['alive'] and sp[4,MID,MID]!=1):raise ValueError('ego center invalid')
    # No hidden bounce data; unused channels remain zero. Objects outside the
    # convex board due to an unusual public state remain in their actual cell,
    # not remapped to a false location; report count for any model-mask risk.
    result=(sp,MID*POS+MID)
    if not audit:return result
    return result+(dict(radius=radius,cell=cell,half_extent=9.5*cell,max_abs_grid=float(np.max(np.abs(points))),board_cells=int(board.sum()),zone_cells=int(sp[2].sum()),wall_cells=int(wallmask.sum()),wall_counts=wallcounts,sprites_outside_board_mask=outside),)
