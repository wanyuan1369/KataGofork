"""R211 independent public synthetic row-plan source-semantic tests (73 fixed cases).
Run inside the independently established isolated runtime only:
    python -B /control/module_suite.py /input /out
No private artifact, trainer, game, Git subprocess or old research runner.
"""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import socket
import struct
import sys
from types import SimpleNamespace
from typing import Sequence
import zipfile

REG_SHA = "219c8e21f99be0d8c0b75de72a91fd172e052010c5389ae6ee25638b300856c4"
BIND_SHA = "bf7379ca114b8012d276e5c53503ed4f8e65ed545d38d88c79d94e75305c098e"
MODULE_SHA = "c653ae37c3e0a7be7892916d6a2617b778916e5f6a217c79c5dc305171891654"
O_SHA = "651ea7499001aea35d1c2c7a101d61520d7d8a9b2b890f17d934f4e23133725d"
F_SHA = "e8dc0c8ae84ebd595066c5befe11cf366cfaddfb993cc843bc2400681f2fbb2b"
PY_EXE = "/runtime/bin/python3.12"
PY_EXE_SHA = "a9daa2903823e8bc0ce562bcf07be5a9ae27cf5d9d6dccf492438f0a310c0982"
PY_LIB = "/runtime/lib/libpython3.12.so.1.0"
PY_LIB_SHA = "b3e907bf0aab560bf49d5f15d24f7e262e74c048143fd5e1d4d95ef80619ac1c"
COUNTS = {"old": 40, "middle": 60, "new": 30}
KEY = "binaryInputNCHWPacked.npy"
KEYS = ("total", "excluded", "available", "counted", "desired", "used", "range", "selected")
SCHEMA = "katatank-manifest-row-plan-v1"
RECEIPT_SCHEMA = "katatank-missing-prefix-receipt-v1"

class SuiteError(RuntimeError):
    pass

def check(condition, message):
    if not condition:
        raise SuiteError(message)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")

def write_json(path, obj):
    path.write_bytes(canonical(obj))

def fixed(path, expected):
    check(path.is_file() and path.resolve() == path, "missing or noncanonical fixed input: "+str(path))
    raw = path.read_bytes()
    check(sha(raw) == expected, "fixed input SHA mismatch: "+str(path))
    return raw

def isolate(input_root, out):
    check(sys.flags.optimize == 0, "optimized interpreter forbidden")
    check(tuple(sys.version_info[:3]) == (3,12,16) and sys.version_info.releaselevel == "final",
          "exact Python 3.12.16 required")
    check(sys.executable == PY_EXE, "exact Python executable path required")
    python_exe_sha=sha(fixed(Path(PY_EXE),PY_EXE_SHA))
    python_lib_sha=sha(fixed(Path(PY_LIB),PY_LIB_SHA))
    check(input_root == Path("/input") and out == Path("/out"), "fixed mount path mismatch")
    check(Path(__file__).resolve().parent == Path("/control"), "unregistered control path")
    flags = {}
    for p, wanted in ((Path("/"), True), (Path("/input"), True),
                      (Path("/control"), True), (Path("/runtime"), True), (Path("/out"), False)):
        check(p.resolve() == p and p.is_dir(), "missing mount")
        readonly = bool(os.statvfs(p).f_flag & os.ST_RDONLY)
        flags[str(p)] = readonly
        check(readonly == wanted, "readonly proof mismatch "+str(p))
    check(not Path("/workspace").exists(), "host workspace exposed")
    status = Path("/proc/self/status").read_text()
    cap = re.search(r"^CapEff:\s+([0-9a-f]+)$", status, re.M)
    nnp = re.search(r"^NoNewPrivs:\s+(\d+)$", status, re.M)
    check(cap is not None and int(cap.group(1), 16) == 0, "effective capabilities not dropped")
    check(nnp is not None and nnp.group(1) == "1", "NoNewPrivs missing")
    route = Path("/proc/net/route").read_text().splitlines()
    check(len(route) == 0 or (len(route) == 1 and route[0].split()[:4] ==
          ["Iface", "Destination", "Gateway", "Flags"] and "Mask" in route[0].split()),
          "network routes present or invalid route table")
    with socket.socket() as sock:
        sock.settimeout(1)
        net = sock.connect_ex(("192.0.2.1", 9))
    check(net == 101, "isolated test-net unreachability not proved")
    namespaces = {name: os.readlink("/proc/self/ns/"+name) for name in ("user","net","mnt","pid")}
    # Read-only mount proof also tested as actual EROFS; only create a fresh path
    # if a misconfigured mount were writable, so never overwrite existing input.
    probes = {}
    for p in (Path("/"), Path("/input"), Path("/control")):
        probe = p/".r211-module-readonly-negative"
        check(not probe.exists(), "unexpected probe path")
        try:
            fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except OSError as e:
            probes[str(p)] = e.errno
            check(e.errno == 30, "expected EROFS, got "+str(e.errno))
        else:
            os.close(fd)
            raise SuiteError("readonly probe unexpectedly writable")
    # /out is a new private writable mount independent of input.
    output_probe = out/".r211-module-write-positive"
    check(not output_probe.exists(), "stale output probe")
    with output_probe.open("xb") as f:
        f.write(b"r211 synthetic output probe")
    check(output_probe.read_bytes() == b"r211 synthetic output probe", "write/read probe mismatch")
    output_probe.unlink()
    return {"readonly":flags,"CapEff":cap.group(1),"NoNewPrivs":nnp.group(1),
            "workspace_absent":True,"route_lines":route,"test_net_connect_ex":net,
            "namespaces":namespaces,"readonly_probe_errno":probes,"out_writable":True,
            "runtime":{"python_version":list(sys.version_info),"executable":sys.executable,
                       "executable_sha256":python_exe_sha,"libpython":PY_LIB,"libpython_sha256":python_lib_sha}}

def install_effect_observer(out):
    """Audit observed main-process effects after the isolation probe.
    The actual OS jail remains the enforcement boundary; this hook is an
    independent explicit refusal of Python-audited subprocess/network and
    writes outside /out, not a claim to intercept arbitrary native syscalls.
    """
    effects={"writes":[],"process":[],"network":[],"unauthorized":[]}
    def confined(path):
        if not isinstance(path,(str,bytes,os.PathLike)):
            return False
        p=Path(os.fsdecode(path))
        if not p.is_absolute():p=Path.cwd()/p
        return p.resolve(strict=False).is_relative_to(out)
    def refuse(kind,event,info):
        row={"event":event,"arguments":info}
        effects[kind].append(row);effects["unauthorized"].append(row)
        raise SuiteError("unauthorized observed effect: "+event)
    def hook(event,args):
        if event in ("subprocess.Popen","os.system","os.exec","os.posix_spawn",
                     "os.fork","os.forkpty","os.spawn"):
            refuse("process",event,str(args))
        if event.startswith("socket."):
            refuse("network",event,str(args))
        paths=[]
        if event=="open" and args:
            path=args[0];flags=args[2] if len(args)>2 else None
            if isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                paths=[path]
        elif event in ("os.mkdir","os.rmdir","os.remove","os.unlink","os.chmod","os.chown","os.utime",
                       "os.truncate","os.setxattr","os.removexattr","os.mkfifo","os.mknod"):
            paths=list(args[:1])
        elif event in ("os.rename","os.replace","os.link","os.symlink"):
            paths=list(args[:2])
        if paths:
            row={"event":event,"paths":[str(x) for x in paths]}
            if not all(confined(p) for p in paths):
                refuse("writes",event,row["paths"])
            effects["writes"].append(row)
    sys.addaudithook(hook)
    return effects

def verify_public_npz(raw, meta):
    check(sha(raw)==meta["sha256"] and len(raw)==meta["bytes"], "public NPZ SHA/length")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        check(z.namelist()==[meta["key"]], "unexpected synthetic ZIP members")
        info=z.infolist()[0]
        check(info.date_time==(1980,1,1,0,0,0) and info.compress_type==zipfile.ZIP_STORED, "synthetic ZIP recipe")
        data=z.read(info)
    check(data[:8]==b"\x93NUMPY\x01\x00", "synthetic NPY v1")
    hlen=struct.unpack("<H",data[8:10])[0]
    header=data[10:10+hlen]
    check((10+hlen)%64==0 and header.rstrip()==(
          "{'descr': '|u1', 'fortran_order': False, 'shape': (%d, 1), }"%meta["rows"]).encode("ascii"),
          "synthetic header")
    check(data[10+hlen:]==bytes(meta["rows"]), "nonzero or wrong synthetic payload")

def function(tree,name):
    xs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    check(len(xs)==1,"source function unavailable: "+name)
    return xs[0]

def execute_ast(nodes, env, label):
    exec(compile(ast.Module(body=nodes,type_ignores=[]),label,"exec"),env)

def source_math(src, np):
    tree=ast.parse(src)
    env={"np":np}
    execute_ast([function(tree,"compute_desired_num_rows")],env,"fixed original scalar math")
    return env["compute_desired_num_rows"]

class OriginalExit(Exception):
    pass

def original_exit(code):
    raise OriginalExit(code)

def oracle(src, live, folder, excludes, params, np, skip=(None,None)):
    # Exact public source blocks. No shell, Git or unregistered module imports.
    tree=ast.parse(src)
    blocks=[x.body for x in tree.body if isinstance(x,ast.If) and "__main__" in ast.unparse(x.test)]
    check(len(blocks)==1,"missing original main")
    body=blocks[0]
    env=dict(np=np,os=os,zipfile=zipfile,TimeStuff=lambda *_:contextlib.nullcontext(),
             sys=SimpleNamespace(exit=original_exit),dirs=[str(folder)],summary_data_by_dirpath={},
             exclude_basename=False,exclude_set={str(x) for x in excludes},min_rows=params["min_rows"],
             add_to_data_rows=params["offset"],max_rows=params["max_rows"],
             taper_window_exponent=params["exponent"],expand_window_per_row=params["expand"],
             taper_window_scale=params["scale"],skip_mtime_range_start=skip[0],skip_mtime_range_end=skip[1])
    names=["compute_desired_num_rows","get_numpy_npz_headers","compute_num_rows","is_temp_npz_like"]
    if live:names.append("compute_num_rows_of_excluded")
    execute_ast([function(tree,n) for n in names],env,"original header and scalar functions")
    def lines(lo,hi):
        execute_ast([x for x in body if lo<=x.lineno<=hi],env,"original exact statement block")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        if live:lines(976,985);lines(1057,1057)
        else:lines(968,973);lines(1040,1040)
        # Sequential header calls are equivalent to Pool.map for this tiny
        # deterministic immutable list, and avoid unavailable process/IPC.
        header=dict(env["compute_num_rows"](p) for p in env["files_with_unknown_num_rows"])
        if live:header.update(env["compute_num_rows_of_excluded"](p) for p in env["excluded_files_with_unknown_num_rows"])
        env["all_files"]=[(x[0],x[1],header[x[0]]) if len(x)<3 else x for x in env["all_files"]]
        if live:
            lines(1075,1098);lines(1106,1117);lines(1120,1178)
        else:
            lines(1057,1077);lines(1085,1094);lines(1097,1148)
    intervals={}
    for s in log.getvalue().splitlines():
        match=re.fullmatch(r"Using: (.*) \((-?\d+)-(-?\d+)\) \(\d+/\d+ desired rows\)",s)
        if match:intervals[match[1]]=[int(match[2]),int(match[3])]
    selected=[[Path(p).stem,n,intervals[p]] for p,n in env["desired_input_files"]]
    return {"total":env["num_rows_total"],"excluded":env.get("num_rows_excluded",0),
            "available":env.get("num_rows_available",env["num_rows_total"]),
            "counted":env["num_usable_rows"](),"desired":env["desired_num_rows"],
            "used":env["num_rows_used"],"range":[env["min_start_row"],env["max_end_row"]],
            "selected":selected,"headers":[[Path(p).name,n] for p,n in header.items()],
            "log":log.getvalue()}

def metric(x):
    return {k:x[k] for k in KEYS}

def math_plan(m):
    records=[x for x in m["records"] if x["kind"]=="present"]
    T=sum(x["rows"] for x in records)
    excluded=set(m["excludes"])
    E=sum(x["rows"] for x in records if x["id"] in excluded)
    U=min(m["min_rows"],sum(x["rows"] for x in records if x["random"]))+sum(
       x["rows"] for x in records if not x["random"])
    check(m["exponent"]==1.0,"independent analytic fixture requires exponent1")
    D=max(m["min_rows"],int((U-m["min_rows"]+m["offset"])*m["expand"]+m["min_rows"]))
    if m["max_rows"] is not None:D=min(D,m["max_rows"])
    selected=[];used=0
    for x in reversed(records):
        if x["id"] not in excluded:
            selected.append([x["id"],x["rows"],[x["start"],x["end"]]])
            used+=x["rows"]
            if used>=D:break
    return dict(total=T,excluded=E,available=T-E,counted=U,desired=D,used=used,
                range=[min(x[2][0] for x in selected),T+m["offset"]],selected=selected)

def original_permutation(src, selected, seed, keep, np):
    tree=ast.parse(src)
    env={"np":SimpleNamespace(ndarray=np.ndarray,random=np.random.RandomState(seed)),"Sequence":Sequence}
    execute_ast([function(tree,n) for n in ("assert_batch_dim_matches","joint_shuffle_take_first_n")],
                env,"pinned original permutation")
    refs=[[sid,i] for sid,n,_ in selected for i in range(n)]
    n=len(refs) if keep is None else min(keep,len(refs))
    a=[refs[int(i)] for i in env["joint_shuffle_take_first_n"](n,[np.arange(len(refs),dtype=np.int64)])[0]]
    b=[refs[int(i)] for i in np.random.RandomState(seed).permutation(len(refs))[:n]]
    check(a==b,"original versus independent RandomState mismatch")
    return a

def record(ident,path,raw,rows,start,kind="present",random=False):
    return dict(id=ident,path=path,sha256=sha(raw),rows=rows,row_key=KEY,kind=kind,random=random,
                start=start,end=start+rows,receipt_path=None,receipt_sha256=None)

def put(path, raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)

def receipt(root,r):
    r["receipt_path"]="receipts/"+r["id"]+".json"
    raw=canonical({"schema":RECEIPT_SCHEMA,**{k:r[k] for k in ("id","path","sha256","rows","start","end")}})
    put(root/r["receipt_path"],raw);r["receipt_sha256"]=sha(raw)

def fixture(root, case, fixtures, times):
    records=[];offset=case["missing_prefix"]
    if offset:
        check(offset in (100,140),"unknown public fixture prefix")
        r=record("synthetic_prior","source/archived-prior.npz",b"R211_PUBLIC_SYNTHETIC_PRIOR_100",100,0,"missing")
        receipt(root,r);records.append(r)
    if offset==140:
        r=record("old","source/old.npz",fixtures["old"],40,100,"missing")
        receipt(root,r);records.append(r)
    start=offset
    for n in case["present"]:
        rnd=n in case["random"]
        rel=("source/random/tdata/" if rnd else "source/")+n+".npz"
        f=root/rel
        put(f,fixtures[n]);os.utime(f,(times[n],times[n]))
        r=record(n,rel,fixtures[n],COUNTS[n],start,random=rnd)
        records.append(r);start=r["end"]
    m=dict(schema=SCHEMA,offset=offset,records=records,excludes=list(case["excludes"]),
           min_rows=case["min_rows"],max_rows=case["max_rows"],exponent=case["exponent"],
           expand=case["expand"],scale=case["scale"],seed=case["seed"],keep_rows=case["keep_rows"])
    write_json(root/"manifest.json",m)
    return m

def actual_plan(module, m, root, source):
    raw=canonical(m)
    return module.plan_rows(raw,sha(raw),root,source)

def positive(root, spec, fixtures, times, module, O,F,np):
    m=fixture(root,spec,fixtures,times)
    raw=canonical(m)
    excludes=[root/x["path"] for x in m["records"] if x["id"] in m["excludes"]]
    original=oracle(O,True,root/"source",excludes,m,np)
    plan=module.plan_rows(raw,sha(raw),root,O)
    preview=module.preview_refs(raw,sha(raw),root,O,plan)
    verified=module.verify_plan_and_preview(raw,sha(raw),root,O,plan,preview)
    independent=math_plan(m)
    refs=original_permutation(O,independent["selected"],m["seed"],m["keep_rows"],np)
    old_refs=original_permutation(F,independent["selected"],m["seed"],m["keep_rows"],np)
    write_json(root/"original-oracle.json",original)
    write_json(root/"plan.json",plan);write_json(root/"preview.json",preview)
    write_json(root/"independent-math.json",independent)
    write_json(root/"expected-refs.json",refs)
    check(metric(original)==spec["expected"]==metric(plan)==independent,"positive metrics/interval discrepancy")
    check(refs==old_refs==preview["refs"] and verified==(plan,preview),"positive refs/authenticated verification discrepancy")
    aux={}
    if spec["id"]=="P3_UNCAPPED":
        old=oracle(F,False,root/"source",excludes,m,np)
        write_json(root/"original-fork-extra.json",old)
        check(old["desired"]==40 and old["total"]==70,"uncapped original fork delta")
        aux["old_desired"]=40
    return {"actual":metric(plan),"oracle":metric(original),"refs":len(refs),
            "reference_sha256":sha(canonical(refs)), "manifest_sha256":sha(raw),
            "plan_sha256":sha(canonical(plan)),"preview_sha256":sha(canonical(preview)), "aux":aux}

def historical(root,spec,fixtures,times,O,F,np):
    name=spec["id"];live=name.startswith("live")
    for n,data in fixtures.items():
        p=root/(n+".npz");put(p,data);os.utime(p,(times[n],times[n]))
    ex=[root/"broken.npz"]
    if name.endswith("_excluded"):ex.append(root/"middle.npz")
    params=dict(offset=100,min_rows=20,max_rows=50,exponent=1.,expand=1.,scale=None)
    write_json(root/"oracle-input.json",{"params":params,"excluded":[p.name for p in ex],"live":live})
    actual=oracle(O if live else F,live,root,ex,params,np)
    write_json(root/"original-oracle.json",actual)
    expected=spec["expected"]|{"selected":spec["selected_public_basename_counts"]}
    got=metric(actual);got["selected"]=[x[:2] for x in got["selected"]]
    check(got==expected,"historical original discrepancy")
    return {"actual":got,"oracle_sha256":sha(canonical(actual))}

def caveat(root,spec,fixtures,times,O,np):
    for n,data in fixtures.items():
        if spec["id"].startswith("C01") and n=="middle":continue
        p=root/(n+".npz");put(p,data);os.utime(p,(times[n],times[n]))
    params=dict(offset=100,min_rows=20,max_rows=50,exponent=1.,expand=1.,scale=None)
    ex=[root/"broken.npz"];skip=(None,None)
    if spec["id"].startswith("C01"):params["offset"]=160
    elif spec["id"].startswith("C02"):params["offset"]=160;ex.append(root/"middle.npz")
    elif spec["id"].startswith("C03"):skip=(101,101)
    else:raise SuiteError("unknown caveat")
    write_json(root/"oracle-input.json",{"params":params,"excluded":[p.name for p in ex],"skip":skip})
    actual=oracle(O,True,root,ex,params,np)
    write_json(root/"original-oracle.json",actual)
    check(actual["range"]==spec["range"],"caveat range")
    for k in ("total","excluded"):
        if k in spec:check(actual[k]==spec[k],"caveat "+k)
    return {"actual":metric(actual),"oracle_sha256":sha(canonical(actual))}

def duplicate_zip(path):
    with zipfile.ZipFile(path,"a") as z:
        data=z.read(KEY)
        # Explicit stable public timestamp; not the private S03 timestamp.
        info=zipfile.ZipInfo(KEY,date_time=(1980,1,1,0,0,0))
        info.create_system=3;info.external_attr=0o100644<<16;info.compress_type=zipfile.ZIP_STORED
        z.writestr(info,data)

def refusal(root,spec,positives,fixtures,times,module,O,np):
    ident=spec["id"];tag=ident[:3]
    base=positives[3] if tag in ("N09","N35") else positives[0] if tag.startswith("H") else positives[1]
    m=fixture(root,base,fixtures,times)
    before=canonical(m);rs={x["id"]:x for x in m["records"]}
    exp=None;raw=None;source=O;claim=None;prev=None;op="plan";trap=False
    if tag in ("N20","N21","N22","N23","N24","N25") or tag.startswith("H"):
        claim=actual_plan(module,m,root,O)
        if tag.startswith("N"):
            prev=module.preview_refs(before,sha(before),root,O,claim);op="verify"
        else:op="public"
    if tag=="N01":m["excludes"]=["old","middle","new"]
    elif tag=="N02":m.update(min_rows=80,max_rows=None)
    elif tag=="N03":rs["middle"]["id"]="old"
    elif tag=="N04":m["excludes"]=["middle","middle"]
    elif tag=="N05":m["excludes"]=["absent"]
    elif tag=="N06":rs["old"]["sha256"]="0"*64
    elif tag=="N07":
        rs["old"]["rows"]=41;rs["old"]["end"]+=1
        for n in ("middle","new"):rs[n]["start"]+=1;rs[n]["end"]+=1
    elif tag=="N08":put(root/rs["synthetic_prior"]["path"],fixtures["old"])
    elif tag=="N09":rs["old"]["id"]="synthetic_prior"
    elif tag=="N10":m["offset"]=100.0
    elif tag=="N11":m["offset"]=-1
    elif tag=="N12":m["offset"]=101
    elif tag=="N13":rs["middle"]["kind"]="missing"
    elif tag=="N14":rs["new"]["kind"]="missing"
    elif tag=="N15":rs["old"]["start"]+=1
    elif tag=="N16":rs["old"]["end"]+=1
    elif tag=="N17":
        put(root/rs["middle"]["path"],fixtures["broken"]);rs["middle"]["sha256"]=sha(fixtures["broken"])
    elif tag=="N18":put(root/rs["synthetic_prior"]["receipt_path"],b"{}")
    elif tag=="N19":exp="0"*64
    elif tag=="N20":prev["refs"][0]=["middle",0]
    elif tag=="N21":
        sid,i=prev["refs"][0];prev["refs"][0]=[sid,(i+1)%COUNTS[sid]]
    elif tag=="N22":prev["seed"]+=1
    elif tag=="N23":prev["refs"][0],prev["refs"][1]=prev["refs"][1],prev["refs"][0]
    elif tag=="N24":prev["refs"].pop();prev["refs"].append(copy.deepcopy(prev["refs"][0]))
    elif tag=="N25":claim["selected"][0][2][0]+=1
    elif tag=="N26":source=O+b"\n";put(root/"altered-original-shuffle.py",source)
    elif tag=="N27":m["skip_mtime"]=[101,101]
    elif tag=="N28":m["go_history_mask"]=True
    elif tag=="N29":rs["middle"]["path"]=rs["old"]["path"]
    elif tag=="N30":(root/rs["synthetic_prior"]["receipt_path"]).unlink()
    elif tag=="N31":rs["old"]["row_key"]="seat.npy"
    elif tag=="N32":m["offset"]+=60
    elif tag=="N33":rs["old"]["rows"]=40.0
    elif tag=="N34":rs["synthetic_prior"]["start"]+=1
    elif tag=="N35":
        rs["synthetic_prior"]["path"]=rs["old"]["path"];receipt(root,rs["synthetic_prior"])
    elif tag=="N36":m["seed"]+=1;exp=sha(before)
    elif tag=="S01":m["offset"]=True
    elif tag=="S02":raw=b'{"offset":100,'+before[1:]
    elif tag=="S03":
        p=root/rs["old"]["path"];duplicate_zip(p);rs["old"]["sha256"]=sha(p.read_bytes())
    elif tag=="S04":rs["old"]["path"]="../old.npz"
    elif tag=="H01":op="old-public"
    elif tag=="H02":claim["used"]=1
    elif tag=="H03":op="private";trap=True;claim["used"]=1
    elif tag=="H04":
        op="private";trap=True;n=100001;claim["selected"]=[["oversized",n,[0,n]]];claim["used"]=n
    elif tag=="H05":
        op="private";trap=True;n=100001;claim["selected"]=[["oversized",n,[0,n]]];claim["used"]=1
    elif tag=="H06":
        op="private";trap=True;claim["selected"]=[["boolean",True,[0,1]]];claim["used"]=1
    elif tag=="H07":op="plan";rs["old"]["row_key"]=[]
    elif tag=="H08":op="plan";rs["old"]["row_key"]={}
    elif tag in ("H09","H10","H11","H12","H13"):
        op="plan";r=rs["synthetic_prior"];p=root/r["receipt_path"]
        v=p.read_bytes();rr=json.loads(v)
        if tag=="H09":rr["start"]=False;v=canonical(rr)
        elif tag=="H10":rr["start"]=0.0;v=canonical(rr)
        elif tag=="H11":v=b'{"start":0,'+v[1:]
        elif tag=="H12":v=json.dumps(rr,sort_keys=True,indent=2).encode()
        else:rr["rows"]=99;v=canonical(rr)
        p.write_bytes(v);r["receipt_sha256"]=sha(v)
    elif tag=="H14":claim["selected"][0][2][0]+=1
    elif tag=="H15":claim["seed"]+=1
    elif tag=="H16":exp="0"*64
    elif tag=="H17":
        op="private";trap=True;claim["selected"].append(copy.deepcopy(claim["selected"][0]))
        claim["used"]+=claim["selected"][0][1]
    elif tag=="H18":op="private";trap=True;claim["selected"][0][2][1]+=1
    else:raise SuiteError("unknown refusal "+ident)
    if raw is None:raw=canonical(m)
    exp=exp or sha(raw)
    put(root/"mutated-manifest.bin",raw)
    if claim is not None:write_json(root/"claimed-plan.json",claim)
    if prev is not None:write_json(root/"claimed-preview.json",prev)
    inputs={"registered_mutation":spec["mutation"],"operation":op,"expected_manifest_sha256":exp,
            "actual_manifest_sha256":sha(raw),"source_sha256":sha(source),"trap_armed":trap,
            "claimed_plan_sha256":None if claim is None else sha(canonical(claim)),
            "claimed_preview_sha256":None if prev is None else sha(canonical(prev))}
    write_json(root/"refusal-input.json",inputs)
    calls=[]
    def trap_arange(*a,**kw):
        calls.append("arange reached")
        raise SuiteError("preallocation trap reached")
    saved=module.np.arange
    if trap:module.np.arange=trap_arange
    reason=None;err_type=None
    try:
        if op=="verify":
            module.verify_plan_and_preview(raw,exp,root,source,claim,prev)
        elif op=="public":module.preview_refs(raw,exp,root,source,claim)
        elif op=="old-public":module.preview_refs(claim,source)
        elif op=="private":module._preview_verified_plan(claim,source)
        else:module.plan_rows(raw,exp,root,source)
    except module.PlanError as e:reason=str(e);err_type=type(e).__name__
    finally:
        if trap:module.np.arange=saved
    outcome={**inputs,"expected_reason":spec["expected_reason"],"actual_reason":reason,
             "error_type":err_type,"allocation_calls":len(calls)}
    write_json(root/"refusal-output.json",outcome)
    check(reason is not None and spec["expected_reason"] in reason and not calls,"refusal failed: "+ident)
    return outcome

def static_guard_check(src):
    tree=ast.parse(src)
    f=function(tree,"_preview_verified_plan")
    body=[(n.lineno,ast.unparse(n)) for n in f.body]
    def find(s):
        xs=[i for i,(line,t) in enumerate(body) if s in t]
        check(len(xs)==1,"guard anchor absent or ambiguous "+s)
        return xs[0]
    types=find("for row in plan['selected']")
    count=find("total == plan['used']")
    maximum=find("total <= MAX_PREVIEW_ROWS")
    allocation=find("refs = [[sid, i]")
    numpy_alloc=find("np.arange")
    check(types<count<maximum<allocation<numpy_alloc,"selected allocation guard order incorrect")
    check(all(x in body[types][1] for x in ("sid not in ids","_positive_int(n)","interval[1] - interval[0] == n")),
          "missing types/unique/interval checks")
    pub=ast.unparse(function(tree,"preview_refs"))
    verify=ast.unparse(function(tree,"verify_plan_and_preview"))
    receipt_source=ast.unparse(function(tree,"_receipt"))
    check(pub.index("plan_rows(")<pub.index("_preview_verified_plan(") and
          verify.index("plan_rows(")<verify.index("_preview_verified_plan("),"public reauthentication missing")
    check("raw == canonical(expected)" in receipt_source and "_json(raw)" in receipt_source,"strict receipt bytes absent")
    return {"type_check_line":body[types][0],"count_line":body[count][0],"limit_line":body[maximum][0],
            "list_allocation_line":body[allocation][0],"numpy_allocation_line":body[numpy_alloc][0]}

def main():
    check(len(sys.argv)==3,"usage: module_suite.py /input /out")
    inp=Path(sys.argv[1]);out=Path(sys.argv[2]);proof=isolate(inp,out)
    effects=install_effect_observer(out)
    registration=json.loads(fixed(inp/"registration-public.json",REG_SHA))
    bindings=json.loads(fixed(inp/"bindings-public.json",BIND_SHA))
    check(bindings["registration_sha256"]==REG_SHA,"binding registration mismatch")
    source=fixed(inp/"manifest_row_plan.py",MODULE_SHA)
    O=fixed(inp/"official-shuffle.py",O_SHA);F=fixed(inp/"fork-shuffle.py",F_SHA)
    recipe=registration["public_fixture_recipe"]
    fixed(inp/"synthetic_npz.py",recipe["script_sha256"])
    fixtures={}
    for n,meta in recipe["fixture_hashes"].items():
        check(n in ("old","middle","new","broken"),"unknown fixture")
        data=fixed(inp/"fixtures"/(n+".npz"),meta["sha256"])
        verify_public_npz(data,meta);fixtures[n]=data
    check(set(fixtures)=={"old","middle","new","broken"},"incomplete fixtures")
    proof["input_hashes"]={"registration":REG_SHA,"bindings":BIND_SHA,"module":MODULE_SHA,
                          "official":O_SHA,"fork":F_SHA,"recipe":recipe["script_sha256"],
                          "fixture":{k:sha(v) for k,v in fixtures.items()}}
    proof["suite_sha256"]=sha(Path(__file__).read_bytes())
    guards=static_guard_check(source)
    # Load only the exact verified opt-in module, with fixed source path.
    import numpy as np
    check(np.__version__=="2.3.5","NumPy version not locked")
    spec=importlib.util.spec_from_file_location("r211_reviewed_module",inp/"manifest_row_plan.py")
    check(spec is not None and spec.loader is not None,"module loader")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    root=out/"module-fixtures";root.mkdir(exist_ok=False)
    result_path=out/"module-result.json"
    check(not result_path.exists(),"stale result")
    mc=registration["module_cases"];neg=bindings["module_strict_negatives"]
    original_neg={x["id"]:x for x in mc["strict_negatives"]}
    check(len(neg)==58 and len(original_neg)==58 and set(original_neg)=={x["id"] for x in neg},"negative registry mismatch")
    for n in neg:
        a=original_neg[n["id"]];check(n["expected_reason"]==a.get("expected_reason",a.get("expected")),"negative expected reason mismatch")
    check(len(mc["positive"])==8 and len(mc["original_source_old_live"])==4 and len(mc["original_caveats"])==3,"frozen denominators")
    tests=[]
    def attempt(group,spec,fn):
        p=root/group/spec["id"];p.mkdir(parents=True,exist_ok=False)
        write_json(p/"registered-case.json",spec)
        try:
            data=fn(p,spec);row={"id":spec["id"],"group":group,"pass":True,"evidence":data}
        except Exception as e:
            row={"id":spec["id"],"group":group,"pass":False,"error_type":type(e).__name__,"error":str(e)}
        write_json(p/"case-result.json",row);tests.append(row)
        print(spec["id"],"PASS" if row["pass"] else "FAIL",flush=True)
    for p in mc["positive"]:
        attempt("positive",p,lambda root,x:positive(root,x,fixtures,recipe["time_ordering"],module,O,F,np))
    for p in mc["original_source_old_live"]:
        attempt("historical",p,lambda root,x:historical(root,x,fixtures,recipe["time_ordering"],O,F,np))
    for p in mc["original_caveats"]:
        attempt("caveat",p,lambda root,x:caveat(root,x,fixtures,recipe["time_ordering"],O,np))
    for p in neg:
        attempt("strict-negative",p,lambda root,x:refusal(root,x,mc["positive"],fixtures,recipe["time_ordering"],module,O,np))
    counts={g:{"total":sum(x["group"]==g for x in tests),
               "passed":sum(x["group"]==g and x["pass"] for x in tests)}
            for g in ("positive","historical","caveat","strict-negative")}
    refs=sum(x["evidence"]["refs"] for x in tests if x["group"]=="positive" and x["pass"])
    pass_all=(len(tests)==73 and len({x["id"] for x in tests})==73 and
              all(x["pass"] for x in tests) and refs==580 and not effects["unauthorized"] and
              counts=={"positive":{"total":8,"passed":8},"historical":{"total":4,"passed":4},
                       "caveat":{"total":3,"passed":3},"strict-negative":{"total":58,"passed":58}})
    manifest={}
    for p in root.rglob("*"):
        if p.is_file():
            manifest[p.relative_to(out).as_posix()]=sha(p.read_bytes())
    report={"status":"PASS" if pass_all else "FAIL","scope":"public synthetic row-plan/source semantic fixtures only",
            "isolation_proof":proof,"guard_AST":guards,"counts":counts,"reference_rows":refs,
            "observed_effects":effects, "unauthorized_observed_effects":len(effects["unauthorized"]),
            "effect_scope":"Python audit events after real isolation probes through report assembly; kernel jail separately enforced; final report write is under /out.",
            "test_total":len(tests),"test_passed":sum(x["pass"] for x in tests),"tests":tests,
            "fixture_file_sha256":manifest,"numpy_version":np.__version__,
            "new_games":0,"new_optimizer_steps":0,"deployment":False,"promotion":False}
    write_json(result_path,report)
    return 0 if pass_all else 1

if __name__=="__main__":
    try:sys.exit(main())
    except Exception as exc:
        print("R211 MODULE HARD FAIL:",type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(1)
