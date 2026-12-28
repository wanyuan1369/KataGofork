"""Conservative PUBLIC-only action subset, not a change to game legality.
Allow a 2P shot only in the sufficient immediate-contact case below. A moving
or turning shot, a possible push/reflection, an existing own bullet, or a
shrinking-zone decision is outside the certificate and is NOT permitted.
"""
import math,os
PROFILE='instant-contact-2p-v1'
def profile():
    mode=os.environ.get('KATATANK_FIRE_PROFILE','unrestricted')
    if mode not in ('unrestricted',PROFILE,'forward-contact-2p-v2','locked-flight-2p-v3'):raise ValueError('unknown fire profile')
    return mode
def point_segment(x,y,ax,ay,bx,by):
    dx,dy=bx-ax,by-ay;n=dx*dx+dy*dy
    t=0. if n==0 else min(1.,max(0.,((x-ax)*dx+(y-ay)*dy)/n))
    return math.hypot(x-ax-t*dx,y-ay-t*dy)
def contact(o,c):
    try:return _contact(o,c)
    except (KeyError,IndexError,ValueError,TypeError,OverflowError,StopIteration):return False
def _contact(o,c):
    me=o['self'];players=o['players'];rule=o['rules']
    if len(players)!=2 or o['phase']!='battle' or not me['alive'] or c['physicsHz']!=60 or c['decisionHz']!=15 or rule['version']!='tank-library-v1':return False
    if c['playerId']!=me['id'] or o['tick']+4>60*min(o['zone']['startSeconds'],c['stormStart']):return False
    if any(b['ownerId']==me['id'] for b in o['bullets']):return False
    e=next(x for x in players if x['id']!=me['id'])
    if not e['alive']:return False
    # Worst-case opponent travel over all 4 held-command frames, WITHOUT using
    # unknown cooldown or command. Strict margins exclude grazing/push/roundoff.
    speed=e['moveSpeed'];margin=speed*4/60.;r=6.5 if me['tankType']=='heavy' else 5.
    if me['tankType'] not in ('scout','assault','heavy','sniper','cruiser','barrage') or not 0<=speed<=165 or not 0<me['bulletSpeed']<=225:return False
    x,y=me['x'],me['y'];xx,yy=e['x'],e['y'];ang=me['angle']
    if not all(math.isfinite(v) for v in (x,y,xx,yy,ang,margin)):return False
    bx,by=x+38*math.cos(ang),y+38*math.sin(ang);eps=.05
    # Non-overlap despite opponent motion => the stationary owner is not pushed.
    if math.hypot(xx-x,yy-y)<=32+margin+eps:return False
    # C referee tests min(distance at substep start,end). At EVERY possible
    # release frame, the muzzle start is strictly inside enemy contact radius.
    if math.hypot(xx-bx,yy-by)+margin>=16+r-eps:return False
    m=o['map'];outline=m['outline']
    if len(outline)<3:return False
    segments=[(z['x1'],z['y1'],z['x2'],z['y2']) for z in m['walls']]
    segments.extend((p['x'],p['y'],outline[(j+1)%len(outline)]['x'],outline[(j+1)%len(outline)]['y']) for j,p in enumerate(outline))
    for a,b,cc,d in segments:
        if not all(math.isfinite(v) for v in (a,b,cc,d)):return False
        # Covers entire barrel + first projectile substep; no wall collision.
        if point_segment(x,y,a,b,cc,d)<=38+r+me['bulletSpeed']/60.+eps:return False
        if point_segment(xx,yy,a,b,cc,d)<=16+margin+eps:return False
    return True
def allowed(a,cert):
    return not a.get('fire',False) or (cert and a.get('move',0)==0 and a.get('turn',0)==0)
