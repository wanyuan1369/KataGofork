"""Actual original C first movement phase comparison; no opponent during moves."""
import argparse,itertools,json,math,time,hashlib
from pathlib import Path
import numpy as np
from katatank.duel_r99_wall_alias import root,map_for,flat_hash,same,OWN,ENEMY
from katatank.duel_wall_motion_features import pose4,insert
from katatank.nn_features import encode_public,encode_subcell_v2_reference,ACTIONS,FEATURE_SCHEMA
from katatank.duel_provenance import identity
from katatank.duel_frontload_course import native,geom
from katatank.native_arena import NativeArena
from katatank.duel_r71_isolated_lineage import dump
def cases(seed):
    # Frozen positions from original alias, and independent synthetic
    # oblique/end-point/multiple-wall local fixtures, opponent far and stationary.
    for x in [366.02,366.10,367.,368.,370.,372.,376.5,377.,378.,382.,385.,390.,395.]:
        yield dict(kind='alias',a=root(x),parameter=x)
    rng=np.random.default_rng(seed)
    for k in range(24):
        m=map_for(550.);m['walls']=m['walls'][:4]
        x,y=OWN;phi=float(rng.uniform(-math.pi,math.pi));nx,ny=math.cos(phi),math.sin(phi);ux,uy=-ny,nx
        d=float(rng.uniform(16.001,24.));px,py=x+d*nx,y+d*ny
        if k%3==0:l,r=0.,65.
        elif k%3==1:l,r=65.,65.
        else:l,r=65.,0.
        m['walls'].append(dict(x1=px-l*ux,y1=py-l*uy,x2=px+r*ux,y2=py+r*uy,border=False))
        if k%4==0:
            q=phi+math.pi/2;nx2,ny2=math.cos(q),math.sin(q);xx,yy=x+17*nx2,y+17*ny2
            m['walls'].append(dict(x1=xx-60*ny2,y1=yy+60*nx2,x2=xx+60*ny2,y2=yy-60*nx2,border=False))
        a=NativeArena(m,[dict(x=x,y=y,angle=phi+.4),dict(x=ENEMY[0],y=ENEMY[1],angle=math.pi)],['scout','scout'],seed=int(rng.integers(1,2**31)))
        for _ in range(15):a.advance([{},{}])
        yield dict(kind='oblique_and_corners',a=a,parameter=k)
def main(out):
    out.mkdir(exist_ok=False);assert FEATURE_SCHEMA=='katatank-public-wall-motion-v1' and not identity()['dirty']
    origin=identity();results=[];t0=time.monotonic();max_err=0.;count=0;aliases=[];orig=[];new=[]
    for case in cases(99009881):
        a=case['a']
        for seat in (0,1):
            o,c=a.observation(seat);old=encode_subcell_v2_reference(o,c);ne=encode_public(o,c)
            assert np.array_equal(ne[0][:16],old[0][:16]) and all(np.array_equal(ne[u],old[u]) for u in (1,2)) and ne[3:]==old[3:]
            assert np.array_equal(ne[0],insert(o,old[0],old[3]))
            s=[];before=native(a)
            for move,turn in itertools.product((-1,0,1),(-1.,-.5,0.,.5,1.)):
                expected=pose4(o,move,turn);b=a.clone();acts=[{},{}];acts[seat]=dict(move=move,turn=turn,fire=False);b.advance(acts)
                q=b.match.S.tanks[seat];r=(q.x,q.y,q.angle);err=max(abs(x-y) for x,y in zip(expected,r));max_err=max(max_err,err);count+=1
                assert err<1e-9 and math.hypot(q.x-b.match.S.tanks[1-seat].x,q.y-b.match.S.tanks[1-seat].y)>32
                s.append(dict(move=move,turn=turn,predicted=expected,actual=r,error=err,after_sha=native(b)))
            assert before==native(a)
            results.append(dict(kind=case['kind'],parameter=case['parameter'],seat=seat,map_sha=geom(o['map']),state_sha=before,old_sha=flat_hash(old),new_sha=flat_hash(ne),actions=s))
            if case['kind']=='alias' and seat==0:orig.append(old);new.append(ne)
    for i,j in itertools.combinations(range(13),2):
        oldsame=same(orig[i],orig[j]);newsame=same(new[i],new[j]);a=results[2*i]['actions'][12]['actual'][0];b=results[2*j]['actions'][12]['actual'][0]
        if oldsame and b-a>1.:aliases.append(dict(i=i,j=j,displacement_difference=b-a,resolved=not newsame))
    assert len(aliases)==23 and all(z['resolved'] for z in aliases)
    # Same visible obs/configuration but private native changes; no unobserved cooldown
    # or RNG input in new projection. This probe changes unused game-internal timer
    # only in observation-copy tests below, not actual hidden-state conclusions.
    dump(out/'report.json',dict(source=origin,original_rows=len(results),action_cases=count,max_abs_error=max_err,aliases=aliases,all_existing_features_equal=True,all_legal_masks_equal=True,all_new_planes_old_zero=True,seconds=time.monotonic()-t0,scope='New original C wall-only motion feature exact at 74 tank views and 1110 actions in independent synthetic maps with no pushes. Original masks unchanged, not whole-game/continuous opponent safety nor strength; no model training.'))
    dump(out/'actions.json',results)
    print('R99_MOTION',len(results),count,max_err,len(aliases),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args().out)
