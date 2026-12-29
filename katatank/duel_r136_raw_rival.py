"""Original self-owned uncensored response for the virtual 2P referee.
Only publicly observable game geometry; no Baby, no downloaded actions.
Finite no-reflection wall-only responses are a scoring heuristic, not safety.
"""
import math
from katatank.duel_r133_course import graph_rival
from katatank.duel_r132_route import Graph
from katatank.duel_wall_motion_features import project,walls_from
from katatank.duel_forward_cert import clipdist
from katatank.nn_features import encode_public,ACTIONS
from katatank.native_arena import action
RESPONSE_ID='r136-public-continuous-direct-finite-response-v1'
REPLIES=((0.,0.),(1.,-1.),(1.,0.),(1.,1.),(-1.,0.))
HORIZON=16;MUZZLE=38.;DT=1/60.;EPS=.05
def poses(t,move,turn,walls,n):
    x,y,ang=float(t['x']),float(t['y']),float(t['angle']);out=[(x,y,ang)]
    for _ in range(n):
        ang+=turn*float(t['turnSpeed'])*DT
        x+=math.cos(ang)*move*float(t['moveSpeed'])*DT;y+=math.sin(ang)*move*float(t['moveSpeed'])*DT
        x,y=project(x,y,walls);out.append((x,y,ang))
    return out
def finite_pick(obs,baseline):
    me=obs['self'];enemy=next(q for q in obs['players'] if q['id']!=me['id'])
    x,y,ex,ey=me['x'],me['y'],enemy['x'],enemy['y'];d=math.hypot(ex-x,ey-y)
    rad=6.5 if me['tankType']=='heavy' else 5.;radius=16.+rad;speed=me['bulletSpeed']
    # Bound only the enumerated short direct-flight horizon, not reachability.
    if d>MUZZLE+HORIZON*speed/60.+radius+HORIZON*(me['moveSpeed']+enemy['moveSpeed'])/60. or obs['tick']+HORIZON>=60*obs['zone']['startSeconds']:
        return None,dict(reason='outside_finite_horizon_or_active_zone')
    if any(b['ownerId']==me['id'] for b in obs['bullets']):
        return None,dict(reason='baseline_own_shell_hold')
    walls=walls_from(obs)
    opp=[poses(enemy,m,t,walls,HORIZON) for m,t in REPLIES]
    err=math.remainder(math.atan2(ey-y,ex-x)-me['angle'],math.tau)
    turns={float(baseline.get('turn',0.)),*[(max(-1.,min(1.,err/(me['turnSpeed']*DT*r)))) for r in (1,2,3,4)]}
    moves={0.,float(baseline.get('move',0.))}
    scored=[]
    for move in sorted(moves):
        for turn in sorted(turns):
            pos=poses(me,move,turn,walls,4);hits=[];blocked=0
            for release in range(1,5):
                px,py,theta=pos[release];dx,dy=math.cos(theta),math.sin(theta)
                mx,my=px+MUZZLE*dx,py+MUZZLE*dy
                # The C barrel is swept from center. Never deliberately aim
                # through a known wall in this no-reflection candidate method.
                if any(clipdist((px,py),(mx,my),*w)<=rad+EPS for w in walls):
                    blocked+=1;continue
                for j,reply in enumerate(opp):
                    for tick in range(release,HORIZON+1):
                        flight=tick-release+1
                        # Start/end of this physics frame are exact endpoints
                        # of original C substeps, conditional on no reflection
                        # and no tank-push. A hit at one is a finite witness.
                        begin=(mx+dx*speed*(flight-1)/60.,my+dy*speed*(flight-1)/60.);end=(mx+dx*speed*flight/60.,my+dy*speed*flight/60.)
                        q=reply[tick][:2]
                        gap=min(math.dist(q,begin),math.dist(q,end))
                        if gap>=radius-EPS:continue
                        if any(clipdist((px,py),end,*w)<=rad+EPS for w in walls):break
                        hits.append(dict(release=release,reply=j,frame=tick,endpoint_gap=gap));break
            if hits:scored.append(dict(move=move,turn=turn,fire=True,count=len(hits),hits=hits,blocked_releases=blocked))
    if not scored:return None,dict(reason='no_finite_direct_endpoint_contact')
    # More sampled direct opportunities, then earlier hit, then the smallest
    # aim departure and less motion; no claim of robust all-response safety.
    best=max(scored,key=lambda q:(q['count'],-min(x['frame'] for x in q['hits']),-abs(q['turn']),-abs(q['move']),-q['turn']))
    return action({k:best[k] for k in ('move','turn','fire')}),dict(reason='finite_direct_contact_candidates',reply_set=REPLIES,horizon=HORIZON,selected=best,candidate_count=len(scored))
def choose(o,c,g,mask=None):
    if o['phase']!='battle':return {},dict(reason='fixed_neutral_preparation')
    if mask is None:mask=encode_public(o,c)[2]
    baseline=graph_rival(o,c,mask,g)
    shot,proof=finite_pick(o,baseline)
    if shot is None:return baseline,dict(**proof,baseline=baseline,used_raw=False)
    return shot,dict(**proof,baseline=baseline,used_raw=True,baseline_v3_legal_fire=bool(any(mask[j] and a.get('fire') for j,a in enumerate(ACTIONS))))
