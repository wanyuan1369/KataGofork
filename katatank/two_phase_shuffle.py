"""Execute the pinned upstream normal and wave shuffles on verified disk row references."""
import ast
from contextlib import contextmanager
from functools import lru_cache,partial
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from types import SimpleNamespace
from typing import Sequence
import numpy as np
from katatank.training_window import ROOT,SOURCE,OID

@lru_cache(maxsize=1)
def _program():
    path=ROOT/SOURCE
    if subprocess.check_output(["git","-C",str(ROOT),"hash-object",str(path)],text=True).strip()!=OID:
        raise RuntimeError("upstream shuffle source drift")
    tree=ast.parse(path.read_text(encoding="utf-8"))
    # Use both original CLI branches as a unit. File discovery, window
    # selection, and the NPZ payload are supplied by our verified disk store.
    branches=[n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=="num_waves <= 1"]
    if len(branches)!=1:raise RuntimeError("upstream shuffle branch missing")
    names={"TimeStuff","get_numpy_npz_headers","assert_batch_dim_matches","assert_list_lengths_match","joint_concatenate",
           "joint_shuffle_take_first_n","shardify","write_one_output_file","merge_bucket",
           "group_files_by_rows","compute_buckets_and_out_files","run_two_phase_shuffle"}
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    if len(tree.body)!=len(names):raise RuntimeError("upstream shuffle definition missing")
    return compile(tree,SOURCE,"exec"),compile(ast.Module(branches,[]),SOURCE,"exec")

def _load(source,refs,*unused,fill_in_qvalues):
    # The original shuffler passes a tuple from our input manifest in phase
    # one and a private intermediate NPZ filename in phase two.
    if isinstance(source,tuple):
        idx,n=source
        rows=np.column_stack((np.full(n,idx,np.int64),np.arange(n,dtype=np.int64)))
    else:
        try:
            with np.load(source,allow_pickle=False) as f:rows=f["refs"]
        except FileNotFoundError as exc:
            raise RuntimeError("missing shuffle shard") from exc
        if rows.dtype!=np.int64 or rows.ndim!=2 or rows.shape[1]!=2:raise ValueError("shard schema")
    refs.append(rows)

def _save(filename,arrs,include_meta,include_qvalues,start,stop):
    if len(arrs)!=1 or include_meta or include_qvalues:raise ValueError("expected row references")
    with open(filename,"xb") as f:np.savez_compressed(f,refs=arrs[0][start:stop])

def _functions(seed,phase,index):
    # Seed the original per-task random draws independently of worker order.
    # All np.random.seed calls in shardify/merge run in spawned processes.
    rng=random.Random(f"KataTank-shuffle-v1/{seed}/{phase}/{index}")
    env=dict(np=np,Sequence=Sequence,json=json,shutil=shutil,time=time,sys=sys,
             print=partial(print,file=sys.stderr),zipfile=zipfile,
             os=SimpleNamespace(urandom=rng.randbytes,path=os.path,makedirs=os.makedirs),
             load_and_accumulate_input_contents=_load,save_output_npz=_save)
    exec(_program()[0],env)
    headers=env["get_numpy_npz_headers"]
    env["compute_num_rows"]=lambda path:(path,headers(path)["refs.npy"][0][0])
    concatenate=env["joint_concatenate"]
    # A reference selects the whole row, including every optional label.
    # No Go score planes or artificial targets are serialized.
    env["joint_concatenate"]=lambda lists:concatenate([lists[0]])
    return env

def _worker(seed,phase,index,args):
    return _functions(seed,phase,index)[phase](*args)

class _Pool:
    """Dispatch source-extracted functions by name across spawn boundaries."""
    def __init__(self,pool,seed):
        self.pool=pool;self.seed=seed
        self.offsets={"shardify":0,"merge_bucket":0}
    def starmap(self,fn,args):
        phase=fn.__name__
        if phase not in self.offsets:raise RuntimeError("unexpected phase")
        start=self.offsets[phase]
        self.offsets[phase]+=len(args)
        return self.pool.starmap(_worker,[(self.seed,phase,i,a) for i,a in enumerate(args,start)])

def validate_shuffle(workers,waves,disk):
    if type(workers)!=int or not 0<=workers<=12 or (workers and not disk):
        raise ValueError("shuffle workers require disk window and 1-12 processes")
    if type(waves)!=int or waves<1 or (waves>1 and not workers):
        raise ValueError("multiple shuffle waves require shuffle workers")

def shuffle_refs(root,counts,seed,keep_rows,workers,*,memory_bytes,disk_bytes,
                 group_rows=80000,bucket_rows=70000,file_rows=70000,waves=1,desired_rows=None):
    """counts maps selected record indices to positive row counts in window order."""
    validate_shuffle(workers,waves,True)
    if type(seed)!=int or not 0<=seed<2**32 or workers==0:
        raise ValueError("shuffle seed or workers")
    if not counts or any(type(i)!=int or i<0 or type(n)!=int or n<=0 for i,n in counts.items()):
        raise ValueError("shuffle manifest")
    if any(type(x)!=int or x<=0 for x in (keep_rows,group_rows,bucket_rows,file_rows)) or bucket_rows%file_rows:
        raise ValueError("shuffle dimensions")
    total=sum(counts.values())
    if total*128>memory_bytes:raise ValueError("shuffle reference budget")
    prob=min(keep_rows,total)/total
    env=_functions(seed,"main",0)
    files=[((i,n),n) for i,n in counts.items()]
    np.random.RandomState(seed).shuffle(files)
    groups=env["group_files_by_rows"](files,group_rows)
    buckets,parts=env["compute_buckets_and_out_files"](total*prob/waves,bucket_rows,file_rows)
    # Conservative estimate for simultaneous wave, shard and output files.
    # A wave has at most one input per original group.
    files_budget=len(groups)*waves*(waves>1)+buckets*(len(groups)+2*parts*waves)
    if total*128+files_budget*512>memory_bytes:raise ValueError("shuffle metadata budget")
    if total*(60 if waves>1 else 40)+4096*files_budget>disk_bytes:
        raise ValueError("shuffle scratch budget")
    expected=sum(round(sum(n for _,n in g)*prob) for g in groups)
    if expected==0:raise ValueError("empty two-phase selection")
    @contextmanager
    def pool_for_seed(n):
        with multiprocessing.get_context("spawn").Pool(n) as pool:yield _Pool(pool,seed)
    with tempfile.TemporaryDirectory(dir=root,prefix=".shuffle-") as tmp:
        env.update(multiprocessing=SimpleNamespace(Pool=pool_for_seed),num_processes=workers,
                   num_waves=waves,desired_input_files=files,out_dir=tmp,out_tmp_dir=tmp,
                   worker_group_size=group_rows,approx_rows_per_bucket=bucket_rows,
                   approx_rows_per_out_file=file_rows,keep_prob=prob,num_rows_in_desired_files=total,
                   desired_num_rows=total if desired_rows is None else desired_rows,
                   approx_rows_to_keep_after_md5=total*prob,include_meta=False,include_qvalues=False)
        exec(_program()[1],env)
        written=env["all_written"]
        # The upstream wave loop skips empty waves.
        if len(written)%(buckets*parts) or len(written)>waves*buckets*parts or sum(n for _,n in written)!=expected:
            raise ValueError("shuffle output counts")
        refs=np.empty((expected,2),np.int64);start=0
        for name,n in written:
            if json.loads(Path(name).with_suffix(".json").read_text())!={"num_rows":n}:
                raise ValueError("shuffle file metadata")
            with np.load(name,allow_pickle=False) as f:
                a=f["refs"]
                if a.dtype!=np.int64 or a.shape!=(n,2):raise ValueError("shuffle output schema")
                refs[start:start+n]=a
            start+=n
    ordered=refs[np.lexsort((refs[:,1],refs[:,0]))]
    if (ordered<0).any() or (ordered[1:]==ordered[:-1]).all(axis=1).any():
        raise ValueError("negative or repeated row reference")
    ends=np.r_[np.flatnonzero(np.diff(ordered[:,0])),expected-1]
    if any(ordered[j,1]>=counts.get(int(ordered[j,0]),0) for j in ends):
        raise ValueError("out-of-window shuffle reference")
    return refs
