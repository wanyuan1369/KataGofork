"""Independent original NNCacheTable reference and tank parity input check."""
import sys,tempfile,json,ctypes as C
from pathlib import Path
from collections import OrderedDict
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from katatank.nn_cache import build_cache,NativeNNCache
from katatank.nn_features import encode,GLOBAL
from katatank.native_arena import NativeArena
def main():
    assert GLOBAL==143
    for n in (2,4,6):
        m=dict(width=1728,height=1152,walls=[],nodes=[],outline=[dict(x=x,y=y) for x,y in [(0,0),(1728,0),(1728,1152),(0,1152)]])
        a=NativeArena(m,[dict(x=300+i*150,y=300,angle=0) for i in range(n)],["assault"]*n,seed=77)
        for seat in range(n):
            g=encode(a,seat)[1]
            assert g[-1]==0 and g[-2]==(1 if n==6 else 0)
    rng=np.random.default_rng(910)
    with tempfile.TemporaryDirectory() as d,NativeNNCache(build_cache(d),3,0) as cache:
        ref=OrderedDict()
        for step in range(1000):
            key=int(rng.integers(0,17)).to_bytes(2,"big")
            if rng.random()<.55:
                val=np.array([step,step+1],np.float64)
                cache.set(key,val);ref[key]=val.copy();ref.move_to_end(key)
                if len(ref)>8:ref.popitem(last=False)
            else:
                got=cache.get(key,2)
                if key not in ref:assert got is None
                else:
                    np.testing.assert_array_equal(got,ref[key]);ref.move_to_end(key)
        # Deliberate collision of same supplied 128-bit hash, distinct full key.
        ptr=C.POINTER(C.c_double);v=np.array([3.],np.float64);out=np.array([0.],np.float64)
        assert cache.dll.kt_cache_set(cache.handle,123,456,b"abc",3,v.ctypes.data_as(ptr),1)==0
        assert cache.dll.kt_cache_get(cache.handle,123,456,b"abd",3,out.ctypes.data_as(ptr),1)==-1
        cache.clear()
        for k in ref:assert cache.get(k,2) is None
    print(json.dumps(dict(lru_reference_operations=1000,forced_hash_collision_rejected=True,neutral_score_parity_seats=[2,4,6])))
if __name__=="__main__":main()
