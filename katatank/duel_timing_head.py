"""Original 2P public-geometry timing auxiliary, trained solely on native
fire/hold outcomes. It never overrides the hard public safety guard. This
experimental head is separately named; not an upstream KataGo component.
"""
import argparse,hashlib,json,math,tempfile
from pathlib import Path
import numpy as np
from katatank.duel_safe_fire import point_segment
from katatank.duel_forward_cert import clipdist
from katatank.duel_event_oracle import Oracle
from katatank.duel_timing import fixture
SCHEMA='public-timing-geometry-v1'
def features(o):
    s=o['self'];e=next(p for p in o['players'] if p['id']!=s['id'])
    x,y=s['x'],s['y'];xx,yy=e['x'],e['y'];a=s['angle'];r=6.5 if s['tankType']=='heavy' else 5.
    ux,uy=math.cos(a),math.sin(a);bx,by=x+38*ux,y+38*uy;ex,ey=xx-x,yy-y;d=math.hypot(ex,ey)
    walls=[(z['x1'],z['y1'],z['x2'],z['y2']) for z in o['map']['walls']]
    lim=64.;lane=min([lim]+[clipdist((x,y),(bx,by),*w) for w in walls]);near=min([lim]+[point_segment(x,y,*w) for w in walls]);muzzle=min([lim]+[point_segment(bx,by,*w) for w in walls])
    return np.array([1.,min(d,256.)/128.,(ux*ex+uy*ey)/max(1,d),abs(ux*ey-uy*ex)/max(1,d),min(128.,math.hypot(xx-bx,yy-by))/(16+r),near/lim,lane/lim,muzzle/lim,min(1.,o['zone']['scale']),e['moveSpeed']/165.,s['bulletSpeed']/225.],dtype=np.float64)
def probability(o,params):
    v=float(np.clip(features(o)@np.asarray(params['weights']),-40.,40.));return 1/(1+math.exp(-v))
def dataset(seeds,oracle):
    X=[];Y=[];facts=[]
    for seed in seeds:
        for positive in (False,True):
            a=fixture(seed,positive);o,_=a.observation(0);control=a.clone();events=[]
            for k in range(32):
                events+=oracle.step(a,[dict(fire=k==0),{}]);oracle.step(control,[{},{}])
            hurt_self=any(v['owner']==0 and v['victim']==0 and v['bounces_before_damage'] for v in events)
            hurt_opp=any(v['owner']==0 and v['victim']==1 for v in events)
            if hurt_self==hurt_opp:raise ValueError('ambiguous physics')
            label=int(hurt_opp)
            if bool(label)!=positive or any(int(control.match.S.tanks[i].hp)!=int(o['players'][i]['hp']) for i in (0,1)):raise ValueError('counterfactual failure')
            X.append(features(o));Y.append(label);facts.append((seed,label,events))
    return np.stack(X),np.asarray(Y),facts
def classify(X,Y,w):
    p=1/(1+np.exp(-np.clip(X@w,-40,40)));return dict(rows=len(Y),safe_prefer_fire=int((p[Y==1]>.5).sum()),unsafe_prefer_hold=int((p[Y==0]<.5).sum()),mean_safe=float(p[Y==1].mean()),mean_unsafe=float(p[Y==0].mean()),brier=float(np.mean((p-Y)**2)))
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);args=a.parse_args();d=Path(args.out);d.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        O=Oracle(tmp);X,y,facts=dataset(range(51000,51064),O);H,t,hold=dataset(range(92000,92048),O)
    w=np.zeros(X.shape[1]);b=classify(H,t,w)
    for i in range(240):
        p=1/(1+np.exp(-np.clip(X@w,-40,40)));reg=.001*w.copy();reg[0]=0;w-=.4*(X.T@(p-y)/len(y)+reg)
    h=dict(schema=SCHEMA,weights=w.tolist(),source='own native game-event counterfactual fixtures',train_seed_range=[51000,51064],heldout_seed_range=[92000,92048],training_examples=len(y),heldout_examples=len(t),before=b,after=classify(H,t,w),scope='fixture corpus only; do not infer real-match win rate or reliable out-of-distribution probabilities')
    (d/'head.json').write_text(json.dumps(h,indent=2)+'\n');(d/'events.json').write_text(json.dumps(dict(training=facts,heldout=hold))+'\n')
if __name__=='__main__':main()
