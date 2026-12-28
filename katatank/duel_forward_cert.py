"""Public sufficient short-flight collision certificate for the calibrated 2P game.
Do not use hidden cooldown, bounce counts, enemy actions, future observations
or a guessed trajectory. Requiring free reachable disks is conservative.
"""
import math
from katatank.duel_safe_fire import point_segment
EPS=.05
def zone_scale(z,t):
    a,h,j,e=(z[k] for k in ('startSeconds','holdStartSeconds','holdEndSeconds','endSeconds'))
    u=math.sqrt(z['holdAreaRatio']);v=math.sqrt(z['finalAreaRatio'])
    if not (a<h<j<e and 0<=v<=u<=1):raise ValueError('zone')
    return 1. if t<=a else 1+(u-1)*(t-a)/(h-a) if t<=h else u if t<=j else u+(v-u)*(t-j)/(e-j) if t<e else v
def clipdist(p,q,a,b,c,d):
    # Closed candidate sweep vs segment, including the mid-segment crossing.
    x,y=p;u,v=q
    def cross(x,y,u,v):return x*v-y*u
    t1=cross(u-x,v-y,a-x,b-y);t2=cross(u-x,v-y,c-x,d-y)
    t3=cross(c-a,d-b,x-a,y-b);t4=cross(c-a,d-b,u-a,v-b)
    if t1*t2<=0 and t3*t4<=0 and max(min(x,u),min(a,c))<=min(max(x,u),max(a,c))+1e-8 and max(min(y,v),min(b,d))<=min(max(y,v),max(b,d))+1e-8:return 0.
    return min(point_segment(x,y,a,b,c,d),point_segment(u,v,a,b,c,d),point_segment(a,b,x,y,u,v),point_segment(c,d,x,y,u,v))
def certifier(o,c):
    try:return _make(o,c)
    except (TypeError,KeyError,IndexError,ValueError,OverflowError,StopIteration):return lambda a:False
def _make(o,c):
    fail=lambda a:False
    if o['phase']!='battle' or len(o['players'])!=2 or c['physicsHz']!=60 or c['decisionHz']!=15 or o['rules']['version']!='tank-library-v1':return fail
    me=o['self'];enemy=next(v for v in o['players'] if v['id']!=me['id'])
    if not(me['alive'] and enemy['alive']) or c['playerId']!=me['id'] or any(b['ownerId']==me['id'] for b in o['bullets']):return fail
    x,y,ang=me['x'],me['y'],me['angle'];ex,ey=enemy['x'],enemy['y'];s=me['moveSpeed'];ev=enemy['moveSpeed'];bv=me['bulletSpeed'];av=me['turnSpeed']
    if not all(math.isfinite(w) for w in (x,y,ang,ex,ey,s,ev,bv,av)) or not(0<s<=165 and 0<=ev<=165 and 0<bv<=225 and 0<av<=4.125):return fail
    if not 32+EPS<math.hypot(ex-x,ey-y)<=112:return fail # only reject, never used as a proof
    rad=6.5 if me['tankType']=='heavy' else 5.;z=o['zone'];t=o['tick']/60
    if abs(zone_scale(z,t)-z['scale'])>1e-8:return fail
    m=o['map'];out=m['outline'];walls=[(w['x1'],w['y1'],w['x2'],w['y2']) for w in m['walls']]
    if len(out)<3:return fail
    rows=[];ccx,ccy=z['cx'],z['cy']
    for i,p in enumerate(out):
        q=out[(i+1)%len(out)];xx,yy=p['x'],p['y'];u,v=q['x'],q['y'];dx,dy=u-xx,v-yy;l=math.hypot(dx,dy)
        if l<1e-9:return fail
        nx,ny=-dy/l,dx/l
        if (ccx-xx)*nx+(ccy-yy)*ny<0:nx,ny=-nx,-ny
        rows.append((xx,yy,nx,ny));walls.append((xx,yy,u,v))
    if not all(math.isfinite(z) for w in walls for z in w):return fail
    nearwall=lambda a,b:min(point_segment(a,b,*v) for v in walls)
    ec=nearwall(ex,ey)
    def iz(a,b,sc):return min((a-(ccx+(u-ccx)*sc))*nx+(b-(ccy+(v-ccy)*sc))*ny for u,v,nx,ny in rows)
    def test(a):
        if not a.get('fire'):return True
        # All possible emission frames must qualify. Future motion after the
        # held command is conservatively enclosed even when not yet chosen.
        pos=[(x,y,ang)]
        for j in range(4):
            px,py,theta=pos[-1];theta+=a.get('turn',0)*av/60
            pos.append((px+math.cos(theta)*s*a.get('move',0)/60,py+math.sin(theta)*s*a.get('move',0)/60,theta))
        clearance=[nearwall(px,py) for px,py,_ in pos]
        bound=0
        for f in range(1,17):
            ci=min(f,4);px,py,_=pos[ci];own=s*max(0,f-4)/60;op=ev*f/60
            if clearance[ci]<=16+own+EPS or ec<=16+op+EPS or math.hypot(px-ex,py-ey)<=32+op+own+EPS:break
            bound=f
        if bound<4:return False
        for release in range(1,5):
            px,py,theta=pos[release];ux,uy=math.cos(theta),math.sin(theta)
            muzzle=(px+38*ux,py+38*uy);proved=False
            for f in range(release,min(bound,release+11)+1):
                age=f-release+1 # no-bounce grace holds for every possible hit step
                # The unchanged C checks both endpoints of every substep.
                # The full-frame end is the final substep endpoint.
                end=(muzzle[0]+ux*bv*age/60,muzzle[1]+uy*bv*age/60)
                if min(math.dist(muzzle,(ex,ey)) if age==1 else float('inf'),math.dist(end,(ex,ey)))+ev*f/60>=16+rad-EPS:continue
                sc=zone_scale(z,t+f/60)
                if min(iz(*end,sc),iz(px,py,sc))<=rad+EPS or iz(ex,ey,sc)<=ev*f/60+EPS:continue
                # Must rule out ANY wall/zone reflection from barrel origin to
                # final endpoint. Opponent can remove a bullet sooner, never
                # redirect it. The C checks own grace throughout this interval.
                if any(clipdist((px,py),end,*w)<=rad+EPS for w in walls):continue
                proved=True;break
            if not proved:return False
        return True
    return test
