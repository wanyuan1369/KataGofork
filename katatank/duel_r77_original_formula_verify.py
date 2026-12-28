"""Direct extraction of original source interpolation + behavior C++ oracle."""
import ctypes as C,hashlib,subprocess,tempfile,sys
from pathlib import Path
import numpy as np
from katatank.duel_r77_temp import *
from katatank.behavior_temperature_oracle import build,checked
d=Path(sys.argv[1]);stage=sys.argv[2]
verify_temp_sources()
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp);sh=checked('cpp/search/searchhelpers.cpp');a=sh.index('double Search::interpolateEarly(');b=sh.index('\n}',a)+2
 src='''#include <cmath>
 struct Board{int x_size=19,y_size=19;};struct History{int turn;int getCurrentTurnNumber() const{return turn;}};
 struct Search{Board rootBoard;History rootHistory;double interpolateEarly(double,double,double)const;};
 using std::sqrt;using std::pow;
 '''+sh[a:b]+'''
 extern "C" double origin(int turn,int x,int y,double h,double e,double l){Search s{{x,y},{turn}};return s.interpolateEarly(h,e,l);}
 '''
 (p/'interp.cpp').write_text(src);subprocess.run(['g++','-std=c++17','-O2','-shared','-fPIC',str(p/'interp.cpp'),'-o',str(p/'interp.so')],check=True)
 dll=C.CDLL(str(p/'interp.so'));dll.origin.argtypes=[C.c_int,C.c_int,C.c_int,C.c_double,C.c_double,C.c_double];dll.origin.restype=C.c_double
 err=0.
 for t in range(1801):
  expected=dll.origin(t,19,19,19.,.75,.15);actual=schedule_temp('schedule',60+4*t);err=max(err,abs(expected-actual))
 assert err<1e-14
 oracle=build(p/'sample');n=0;prob_err=0.
 for f in d.glob(f'{stage}-*/trace.json.gz'):
  z=json.loads(gzip.decompress(f.read_bytes()));mode=f.parent.name.split('-')[-1]
  for tr in z['search']:
   w=np.asarray(tr['behavior_weights'],np.float64);N=len(w);v=(C.c_double*N)(*w);out=(C.c_double*N)();draws=C.c_int()
   t=tr['behavior_temperature'];assert t==schedule_temp(mode,tr['tick'])
   j=oracle.kt_behavior_temperature(v,N,t,1.,tr['behavior_u'],out,C.byref(draws));assert j==tr['chosen'] and draws.value==1
   rel=np.asarray(list(out));pp=rel/rel.sum();prob_err=max(prob_err,float(np.max(np.abs(pp-np.asarray(tr['behavior_prob'])))));n+=1
 assert prob_err<1e-14
 put(d/f'{stage}-original-formula.json',dict(source=identity(),interpolation_cpp_body_sha=H(sh[a:b].encode()),source_blobs=TEMP_SOURCES,turns_checked=1801,interpolation_max_abs_error=err,behavior_cpp_roots=n,behavior_max_abs_error=prob_err,note='Exact original C++ body extracted with explicit caller history/area parameters; known recorded uniform replaces Rand draw only. Tank mapping 15 joint decisions/sec, 19x19 effective raster, prep neutral excluded.'))
 print('R77_ORIGINAL_CPP',n,err,prob_err)
