"""Compile exact pinned upstream scalar sampling function and RNG selection.
Only replace random source with known uniform fixture. No KataGo search run.
"""
import ctypes as C,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OIDS={'cpp/search/searchhelpers.cpp':'45c467c60df3667795e88111a7c7c3a6e50c3d0c','cpp/core/rand.h':'37c1e7ea6b975f2c7725b0b88287a7d37bcbc10e','cpp/search/searchresults.cpp':'645e4e32102078e41ebde6698de0f2b54110070f','cpp/configs/training/selfplay1.cfg':'100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb','cpp/game/boardhistory.cpp':'0eefe8a049c03ba7acdd2db476b5ec16f7335127','cpp/program/play.cpp':'0cf3f02e5c6cdfec4a1d42574006e51169e41010','cpp/program/setup.cpp':'c14c0c6ec14b0e36fc255cb2155248a41e43fbc2'}
def checked(path):
    b=(ROOT/path).read_bytes();oid=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    if oid!=OIDS[path]:raise ValueError('pinned original differs: '+path)
    return b.decode()
def build(out):
    out=Path(out);out.mkdir(exist_ok=True)
    sh=checked('cpp/search/searchhelpers.cpp')
    body=sh[sh.index('uint32_t Search::chooseIndexWithTemperature('):sh.index('void Search::computeDirichletAlphaDistribution(')]
    rr=checked('cpp/core/rand.h')
    a=rr.index('inline uint32_t Rand::nextUInt(const double* relProbs, size_t n)')
    randbody=rr[a:rr.index('inline double Rand::nextDouble()',a)]
    # Real upstream selection and temperature blocks are copied verbatim.
    # The Rand nextDouble(n) source uses explicit provided u rather than PCG/xor.
    src=r'''
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
using namespace std;
#define testAssert(x) do { if(!(x)) throw runtime_error(#x); } while(0)
struct Board {static constexpr int MAX_ARR_SIZE=(19+1)*(19+2)+1;};
struct Rand {
 double u; int draws=0;
 double nextDouble(double n){draws++;return u*n;}
 uint32_t nextUInt(const double* relProbs,size_t n);
};
struct Search{
 static uint32_t chooseIndexWithTemperature(Rand&,const double*,int,double,double,double*);
};
'''+randbody+body+r'''
extern "C" int kt_behavior_temperature(const double *v,int n,double T,double B,double u,double *buf,int *draws) {
 try {Rand r{u};uint32_t idx=Search::chooseIndexWithTemperature(r,v,n,T,B,buf);*draws=r.draws;return (int)idx;}catch(...){return -1;}
}
'''
    p=out/'temperature_upstream.cpp';p.write_text(src)
    so=out/'temperature_upstream.so';subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(p),'-o',str(so)],check=True)
    lib=C.CDLL(str(so));lib.kt_behavior_temperature.argtypes=[C.POINTER(C.c_double),C.c_int,C.c_double,C.c_double,C.c_double,C.POINTER(C.c_double),C.POINTER(C.c_int)];lib.kt_behavior_temperature.restype=C.c_int
    return lib
