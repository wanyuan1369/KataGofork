"""Actual original graph table and mutex pool, with a conservative tank key.

Only a native table boundary. Full graph traversal/catch-up, eviction, search
history/NN model context and node lifetime in real MCTS remain pending.
"""
import ctypes as C
import os
from pathlib import Path
import struct
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SOURCES={
    "cpp/search/searchnodetable.h":"8aa89aa296d732c75cb3a8d82b42469955249ab2",
    "cpp/search/searchnodetable.cpp":"b3b06e300e3cf1b63ba1e4e33e02b2fbabcffc0d",
    "cpp/search/mutexpool.h":"454dd96b040ee085aca099fb686dd7986308a4f4",
    "cpp/search/mutexpool.cpp":"3bed32e553933256dd166a40dd8ef5e0b4329d4d",
    "cpp/core/hash.h":"bbfb8c0dd7149ad970603f090f2c54b40a0215cf",
    "cpp/core/sha2.h":"ae40447bfb3b70a5260cc0fe880e504d37f69be6",
    "cpp/core/sha2.cpp":"38c8070f542fc272e40f6f73eb594bef8d399e4d",
}
def build_graph(directory):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    for p,oid in SOURCES.items():
        actual=subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(ROOT/p)],text=True).strip()
        if actual!=oid:raise RuntimeError("upstream blob mismatch: "+p)
    lib=directory/"libkt_graph.so"
    flags=["-fsanitize=undefined","-fno-sanitize-recover=undefined"] if os.environ.get("KATATANK_GRAPH_UBSAN")=="1" else []
    subprocess.run(["g++","-std=c++17","-O2","-shared","-fPIC","-pthread",*flags,
        str(ROOT/"katatank/cpp/graph_bridge.cpp"),
        *[str(ROOT/p) for p in SOURCES if p.endswith(".cpp")],"-o",str(lib)],check=True)
    dll=C.CDLL(str(lib));P=C.c_void_p;Z=C.c_size_t;U=C.c_uint64
    dll.kt_graph_create.argtypes=[C.c_int];dll.kt_graph_create.restype=P
    dll.kt_graph_delete.argtypes=[P];dll.kt_graph_delete.restype=None
    dll.kt_graph_intern.argtypes=[P,C.c_char_p,Z];dll.kt_graph_intern.restype=U
    dll.kt_graph_hash.argtypes=[C.c_char_p,Z,C.POINTER(U)];dll.kt_graph_hash.restype=C.c_int
    return dll

def state_key(arena,context):
    """In-process key, NOT a portable replay fingerprint.
    Context must identify all nonphysical state relevant to evaluation/search.
    Full native bytes include padding/inactive slots: possible false misses,
    never intentionally merge distinct physical states. No discretization.
    """
    if not isinstance(context,bytes) or not context:raise ValueError("explicit search context required")
    raw,remaining=arena.native_state_bytes()
    changes=bytes(remaining)
    if arena.n not in (2,4,6) or len(changes)!=arena.n or any(v>1 for v in changes):
        raise ValueError("invalid arena switch counters")
    return b"KataTank-native-key-v1\0"+struct.pack(">III",len(raw),len(changes),len(context))+raw+changes+context

class GraphTable:
    def __init__(self,dll,power=4):
        self.dll=dll;self.handle=dll.kt_graph_create(power)
        if not self.handle:raise ValueError("invalid graph shard count")
    def close(self):
        if self.handle:self.dll.kt_graph_delete(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def intern(self,arena,context):
        if not self.handle:raise ValueError("closed graph")
        key=state_key(arena,context)
        ident=self.dll.kt_graph_intern(self.handle,key,len(key))
        if not ident:raise RuntimeError("graph insertion failed or hash collision")
        return ident
    def hash(self,arena,context):
        key=state_key(arena,context);out=(C.c_uint64*2)()
        if self.dll.kt_graph_hash(key,len(key),out)!=0:raise RuntimeError("hash failed")
        return tuple(out)
