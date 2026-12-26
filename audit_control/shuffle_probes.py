"""Reference disk shuffle on real upstream NPZ keys, separate serial dispatch."""
import ast,contextlib,hashlib,json,os,random,subprocess,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

SHUFFLE="25c11680e0a61f47c3863e8ebf67464505d30cd1"

def reference(root,counts,seed,keep,waves,group,bucket,part):
    # Read by object ID, without importing the port or its source-selection code.
    src=subprocess.check_output(["git","cat-file","blob",SHUFFLE])
    tree=ast.parse(src)
    tree.body=[n for n in tree.body if not isinstance(n,ast.If) and
               not (isinstance(n,ast.Import) and n.names[0].name=="psutil")]
    env={}
    exec(compile(tree,"official/shuffle.py","exec"),env)
    counters={"shardify":0,"merge_bucket":0}
    class Serial:
        def starmap(self,fn,items):
            result=[]
            for args in items:
                phase=fn.__name__
                entropy=random.Random(f"KataTank-shuffle-v1/{seed}/{phase}/{counters[phase]}")
                counters[phase]+=1
                env["os"]=SimpleNamespace(urandom=entropy.randbytes,path=os.path,makedirs=os.makedirs)
                result.append(fn(*args))
            return result
    paths=[]
    for i,n in counts.items():
        name=str(root/f"input{i}.npz")
        rows=np.column_stack([np.full(n,i),np.arange(n)]).astype(np.int64)
        labels=rows[:,0:1]*1000+rows[:,1:2]
        # Include legacy targets, metadata, and optionally absent Q values.
        # Marker arrays exercise the upstream I/O layout, not Go semantics.
        extra={} if i%2 else dict(qValueTargetsNCMove=np.broadcast_to(labels[:,:,None],(n,3,1)))
        np.savez(name,binaryInputNCHWPacked=rows,globalInputNC=labels,
                 policyTargetsNCMove=labels[:,:,None],globalTargetsNC=np.tile(labels,(1,64)),
                 scoreDistrN=labels,valueTargetsNCHW=labels[:,:,None,None],metadataInputNC=labels,**extra)
        paths.append((name,n))
    np.random.RandomState(seed).shuffle(paths)
    total=sum(counts.values())
    prob=min(keep,total)/total
    b,p=env["compute_buckets_and_out_files"](total*prob/waves,bucket,part)
    pool=Serial()
    outputs=[]
    def two_phase(name,files,ratio,fill):
        outputs.extend(env["run_two_phase_shuffle"](pool,name,files,str(root),name,b,p,
            str(root/"buckets"),group,ratio,True,True,fill))
    with contextlib.redirect_stdout(sys.stderr):
        if waves==1:
            two_phase("original",paths,prob,True)
        else:
            groups=env["group_files_by_rows"](paths,group)
            folders=[root/f"wave{i}" for i in range(waves)]
            for folder in folders:folder.mkdir()
            pool.starmap(env["shardify"],[(i,g,waves,folders,prob,True,True,True) for i,g in enumerate(groups)])
            for w,folder in enumerate(folders):
                files=[env["compute_num_rows"](str(folder/f"{i}.npz")) for i in range(len(groups))]
                two_phase(f"original{w}_",files,1.0,False)
    out=[]
    for path,n in outputs:
        with np.load(path,allow_pickle=False) as f:
            pairs=f["binaryInputNCHWPacked"]
            if len(pairs)!=n:raise ValueError("reference row count")
            key=pairs[:,0]*1000+pairs[:,1]
            for name in ("globalInputNC","policyTargetsNCMove","globalTargetsNC","scoreDistrN","valueTargetsNCHW","metadataInputNC"):
                np.testing.assert_array_equal(f[name].reshape(n,-1)[:,0] if n else f[name][:,0].reshape(0),key)
            if f["globalTargetsNC"].shape!=(n,80) or np.any(f["globalTargetsNC"][:,64:]):
                raise ValueError("legacy label padding")
            np.testing.assert_array_equal(f["qValueTargetsNCMove"][:,0,0],np.where(pairs[:,0]%2,0,key))
            out.append(pairs)
    return np.concatenate(out)

def main():
    cases=[({8:21,7:7,4:13,3:19,1:15},81,75,1,12,16,4),
           ({8:21,7:7,4:13,3:19,1:15},215,35,1,9,12,6),
           ({8:21,7:7,4:13,3:19,1:15},4,47,3,11,8,4),
           ({4:2,1:3},91,5,8,2,4,1),
           ({5:5,3:5,1:5,0:5},17,10,2,5,4,2)]
    expected=[]
    for case in cases:
        with tempfile.TemporaryDirectory() as d:expected.append(reference(Path(d),*case))
    sys.path.insert(0,str(Path.cwd()))
    from katatank.two_phase_shuffle import shuffle_refs
    results=[]
    for (counts,seed,keep,waves,group,bucket,part),truth in zip(cases,expected):
        with tempfile.TemporaryDirectory() as root:
            observed=shuffle_refs(root,counts,seed,keep,2,memory_bytes=2**24,disk_bytes=2**24,
                                  group_rows=group,bucket_rows=bucket,file_rows=part,waves=waves)
            np.testing.assert_array_equal(observed,truth)
            if list(Path(root).iterdir()):raise ValueError("unclean scratch")
            results.append(dict(waves=waves,requested=keep,observed=len(truth),
                                digest=hashlib.sha256(truth.astype("<i8").tobytes()).hexdigest()))
    if len(expected[-1])!=8:raise ValueError("per-group rounding lost")
    print(json.dumps(dict(upstream_blob=SHUFFLE,exact_row_order=results,
                          compared_rows=sum(map(len,expected)),source="serial original NPZ I/O with controlled entropy")))

if __name__=="__main__":main()
