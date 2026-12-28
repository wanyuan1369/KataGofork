"""Conservative public-state-only virtual Tank Arena single-projectile witness.
Every allowed launch uses the same pinned local game's C solver, not the hidden
match. Opponent can stop a bullet earlier but cannot steer it; prove no push
can reach a stationary shooter over its complete remaining life. Unknown => NO.
"""
from functools import lru_cache
import ctypes as C,hashlib,json,math,subprocess,tempfile,zipfile
from pathlib import Path
from katatank.referee_build import ARCHIVE,ARCHIVE_SHA,SOURCE_SHA,checked,load
from katatank.native_arena import NativeArena
from katatank.duel_safe_fire import point_segment
WRAPPER=r"""
/* Exactly the upstream calibrated game bodies above; this wrapper encloses
 enemy travel while the remaining projectile trajectory is audited. */
int kt_witness(MatchState *base,double enemyx,double enemyy,double espeed,double *dd,int n,int *dur) {
 const double gap=hypot(base->tanks[0].x-enemyx,base->tanks[0].y-enemyy);
 double reach=0.; int bound=0;
 while(bound<610 && bound<base->maxTick-base->tick) {
  reach+=espeed/60.0+1e-8;
  for(int pass=0;pass<4;pass++) {
   int changed=0;
   for(int j=0;j<n;j++) {
    double inc=fmax(0.,16.0000001-fmax(0.,dd[j]-reach));
    if(inc>0.) {reach+=inc; changed=1;}
    if(reach+32.05>=gap) return bound==0?0:kt_flight_test(base,bound,dur);
   }
   if(!changed)break;
  }
  if(reach+32.05>=gap)break;
  bound++;
 }
 return kt_flight_test(base,bound,dur);
}
"""
TEST=r"""
static int kt_flight_test(MatchState *b,int bound,int *dur) {
 if(bound<4)return 0;
 int maxd=0;
 for(int delay=0;delay<4;delay++){
  MatchState s=*b;
  s.tick+=delay;
  if(s.tick>=s.maxTick)continue;
  int ended=0;
  for(int frame=delay+1;frame<=bound;frame++){
   s.tanks[0].fire=frame==delay+1;
   int hp=s.tanks[0].hp;
   step_one_frame(&s);
   if(s.tanks[0].hp!=hp || s.tanks[0].x!=b->tanks[0].x || s.tanks[0].y!=b->tanks[0].y)return 0;
   if(s.nextBulletId!=1)return 0;
   if(s.tanks[0].inFlight==0 || s.tick>=s.maxTick){ended=1;if(frame>maxd)maxd=frame;break;}
  }
  if(!ended)return 0;
 }
 *dur=maxd;return 1;
}
"""
_tmp=None
@lru_cache(maxsize=1)
def compiler():
    global _tmp
    checked(ARCHIVE.read_bytes(),ARCHIVE_SHA);_tmp=tempfile.TemporaryDirectory(prefix='game-public-flight-');d=Path(_tmp.name)
    with zipfile.ZipFile(ARCHIVE) as z:src=checked(z.read('referee.c'),SOURCE_SHA['referee.c'])
    # Decline if the reachability invariant (4 wall passes, no other movement)
    # no longer matches the source. The archive/blob hashes bind all semantics.
    f=d/'flight.c';f.write_bytes(src+b'\n'+TEST.encode()+WRAPPER.encode())
    so=d/'flight.so';subprocess.run(['gcc','-O3','-fPIC','-shared',str(f),'-lm','-o',str(so)],check=True,capture_output=True)
    lib=C.CDLL(str(so));lib.kt_witness.argtypes=[C.POINTER(load().CMatchState),C.c_double,C.c_double,C.c_double,C.POINTER(C.c_double),C.c_int,C.POINTER(C.c_int)];lib.kt_witness.restype=C.c_int
    return lib
@lru_cache(maxsize=16)
def template(map_json,tank_type):
    m=json.loads(map_json);x,y=m['width']/2,m['height']/2
    # Only public map, synthetic spawns/seed and public types create a template.
    # Actual match or hidden referee state can never be passed to this API.
    a=NativeArena(m,[dict(x=x,y=y,angle=0),dict(x=x+80,y=y,angle=0)],[tank_type,'scout'],seed=0)
    return bytes(a.match.S)
def full_flight(o,c):
    if o['phase']!='battle' or len(o['players'])!=2 or c['physicsHz']!=60 or c['decisionHz']!=15 or c['maxSeconds']!=120 or o['rules']['version']!='tank-library-v1':return False,0
    me=o['self'];e=next(v for v in o['players'] if v['id']!=me['id']);x,y,ex,ey=me['x'],me['y'],e['x'],e['y']
    if not me['alive'] or not e['alive'] or c['playerId']!=me['id'] or any(b['ownerId']==me['id'] for b in o['bullets']):return False,0
    if not 0<=e['moveSpeed']<=165 or not 0<=o['tick']<=7199:return False,0
    mp=o['map'];walls=[(z['x1'],z['y1'],z['x2'],z['y2']) for z in mp['walls']]
    if any(point_segment(x,y,*wall)<=16.05 for wall in walls):return False,0
    dd=[point_segment(ex,ey,*wall) for wall in walls]
    R=load();s=R.CMatchState.from_buffer_copy(template(json.dumps(mp,sort_keys=True,separators=(',',':')),me['tankType']))
    publiczone=o['zone']
    expected=(publiczone['cx'],publiczone['cy'],publiczone['startSeconds'],publiczone['holdStartSeconds'],publiczone['holdEndSeconds'],publiczone['endSeconds'],math.sqrt(publiczone['holdAreaRatio']),math.sqrt(publiczone['finalAreaRatio']))
    if any(abs(a-b)>1e-8 for a,b in zip(expected,(s.cx,s.cy,s.stormStart,s.holdS,s.holdE,s.stormEnd,s.holdScale,s.finalScale))):return False,0
    t=s.tanks[0];s.nTanks=1;s.tick=o['tick']
    t.x,t.y,t.angle=x,y,me['angle'];t.mv=0;t.tn=0;t.cooldown=0;t.hp=10000
    if t.bulletSpeed!=me['bulletSpeed'] or not all(math.isfinite(a) for a in (x,y,ex,ey,t.angle,e['moveSpeed'],*dd)):return False,0
    duration=C.c_int();v=compiler().kt_witness(C.byref(s),ex,ey,e['moveSpeed'],(C.c_double*len(dd))(*dd),len(dd),C.byref(duration))
    return bool(v),duration.value
