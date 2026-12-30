"""Public deterministic synthetic header-only fixture recipe; no private input.
No project/source code imported or executed. CI must independently verify SHA.
"""
import io,struct,zipfile,hashlib,json
from pathlib import Path
def npy(n):
    text=("{'descr': '|u1', 'fortran_order': False, 'shape': (%d, 1), }"%n).encode("ascii")
    pad=(- (10+len(text)+1))%64
    header=text+b" "*pad+b"\n"
    return b"\x93NUMPY\x01\x00"+struct.pack("<H",len(header))+header+b"\x00"*n
def fixture(n,key):
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_STORED) as z:
        i=zipfile.ZipInfo(key,date_time=(1980,1,1,0,0,0));i.create_system=3;i.external_attr=0o100644<<16
        i.compress_type=zipfile.ZIP_STORED;z.writestr(i,npy(n))
    return out.getvalue()
def generate(out):
    out=Path(out)
    result={}
    for name,n,key in (("old",40,"binaryInputNCHWPacked.npy"),("middle",60,"binaryInputNCHWPacked.npy"),
                       ("new",30,"binaryInputNCHWPacked.npy"),("broken",1,"unrelated.npy")):
        raw=fixture(n,key)
        result[name]={"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw),"rows":n,"key":key,
                      "payload":"n unsigned 8-bit zeros, shape (n,1)"}
        (out/(name+".npz")).write_bytes(raw)
    return result
if __name__=="__main__":
    import sys
    p=Path(sys.argv[1]);p.mkdir(exist_ok=True)
    d=generate(p)
    print(json.dumps(d,sort_keys=True))
