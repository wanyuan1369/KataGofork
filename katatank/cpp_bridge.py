"""Compile unchanged supplied C physics + minimal C++ search-state adapter."""
import ctypes
from pathlib import Path
import subprocess
from katatank.referee_build import build,load

HERE=Path(__file__).resolve().parent

class Action(ctypes.Structure):
    _fields_=[("move",ctypes.c_double),("turn",ctypes.c_double),
              ("fire",ctypes.c_int),("tankType",ctypes.c_int)]

def build_bridge(directory):
    directory=build(directory)
    original=(directory/"referee.c").read_text()
    marker="static inline double clampd("
    if original.count(marker)!=1:raise RuntimeError("referee layout marker changed")
    prefix=original.split(marker,1)[0]
    (directory/"referee_layout.h").write_text(
        "#pragma once\n"+prefix+
        '\nextern "C" int step_n_frames(MatchState*, int);\n')
    r=load()
    rows=[]
    for name in r.TYPE_NAMES_ORDER:
        s=r.TANK_TYPES[name]
        rows.append("{"+",".join(str(s[k]) for k in
            ("moveSpeed","turnSpeed","bulletSpeed","maxBullets","maxHp"))+"}")
    (directory/"referee_types.hpp").write_text(
        "#pragma once\nstruct TypeSpec { double moveSpeed,turnSpeed,bulletSpeed; int capacity,hp; };\n"
        "inline constexpr TypeSpec TYPE_SPECS[]={"+",".join(rows)+"};\n")
    # Link exactly the same loaded physics shared object as the Python adapter.
    # Avoid independent compiler invocations / FP code-generation differences.
    physics_library=Path(r._LIB._name).resolve()
    if not physics_library.is_file():raise RuntimeError("vendor shared object unavailable")
    library=directory/"libkatatank_bridge.so"
    subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-I",str(directory),
                    str(HERE/"cpp/tank_state.cpp"),str(physics_library),"-lm","-o",str(library)],check=True)
    lib=ctypes.CDLL(str(library))
    lib.katatank_state_size.restype=ctypes.c_size_t
    lib.katatank_state_size.argtypes=[]
    lib.katatank_advance.argtypes=[ctypes.c_void_p,ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),ctypes.POINTER(Action),ctypes.c_int]
    lib.katatank_advance.restype=ctypes.c_int
    if lib.katatank_state_size()!=ctypes.sizeof(r.CMatchState):
        raise RuntimeError("C++ / Python native ABI mismatch")
    return lib
