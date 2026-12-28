"""Test original public raster collision; no historical opponent observations."""
import argparse,itertools,json,math,hashlib,time
from pathlib import Path
import numpy as np
from katatank.native_arena import NativeArena
from katatank.nn_features import encode_public,ACTIONS
from katatank.duel_provenance import identity
from katatank.duel_frontload_course import geom,native
from katatank.duel_r71_isolated_lineage import dump
OWN=(350.0,570.0)
ENEMY=(1720.0,960.0)
def map_for(x):
 w,h=2240,1420;outline=[(0,0),(w,0),(w,h),(0,h)]
 walls=[dict(x1=x1,y1=y1,x2=x2,y2=y2,border=True) for (x1,y1),(x2,y2) in zip(outline,outline[1:]+outline[:1])]
 walls.append(dict(x1=x,y1=260.,x2=x,y2=880.,border=False))
 return dict(width=w,height=h,outline=[dict(x=x1,y=y1) for x1,y1 in outline],walls=walls,nodes=[])
def root(x):
 mp=map_for(x)
 a=NativeArena(mp,[dict(x=OWN[0],y=OWN[1],angle=0.),dict(x=ENEMY[0],y=ENEMY[1],angle=math.pi)],['scout','scout'],seed=9099001)
 for _ in range(15):a.advance([{},{}])
 return a
def flat_hash(enc):
 h=hashlib.sha256()
 for x in enc[:3]:h.update(x.tobytes())
 h.update(str(enc[3:]).encode());return h.hexdigest()
def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a[:3],b[:3])) and a[3:]==b[3:]
def x_result(a,i):
 b=a.clone();b.advance([dict(ACTIONS[i]),{}]);q=b.match.S.tanks[0]
 return (float(q.x),float(q.y),float(q.angle),int(q.hp)),native(b)
def run(out):
 out.mkdir(exist_ok=False)
 # Every input remains legal; compare fixed public geometry variants before seeing result.
 positions=[366.02,366.10,367.0,368.0,370.0,372.0,376.5,377.0,378.0,382.0,385.0,390.0,395.0]
 records=[];obs=[]
 for x in positions:
  a=root(x);o,c=a.observation(0);en=encode_public(o,c)
  own_result,sh=x_result(a,ACTIONS.index(dict(move=1,turn=0,fire=False)))
  records.append(dict(wall=x,map_sha=geom(map_for(x)),encoded_sha=flat_hash(en),legal_fire=[int(i) for i in np.flatnonzero(en[2]) if ACTIONS[i].get('fire')],own_initial=[a.match.S.tanks[0].x,a.match.S.tanks[0].y],own_after4=list(own_result),state_sha=native(a),after_sha=sh))
  obs.append(en)
 pairs=[]
 for i,j in itertools.combinations(range(len(records)),2):
  if same(obs[i],obs[j]) and records[j]['own_after4'][0]-records[i]['own_after4'][0]>1.:
   pairs.append((i,j,records[j]['own_after4'][0]-records[i]['own_after4'][0]))
 dump(out/'registration.json',dict(source=identity(),positions=positions,own=OWN,enemy=ENEMY,scope='Original-C physics in fresh virtual game synthetic maps. Same raw public encode except map wall, no new training or opponent executable.'))
 dump(out/'report.json',dict(records=records,aliases=pairs,scope='Original raster+global+legal+cell+prep exact array equality with real C forward four-frame difference. No claim game win.'))
 print('R99_ALIAS',len(pairs),pairs[:5],flush=True)
 if not pairs:raise RuntimeError('no actual alias')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);run(p.parse_args().out)
