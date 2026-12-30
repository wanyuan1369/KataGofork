"""R210 isolated R209.1 semantic fixture runner, no top-level I/O.

Only explicit main accepts five positional values:
REGISTRATION EVIDENCE_ROOT HARD_REGISTRATION OUT_ROOT RUN_ID.
This file is not the archived runner and does not authorize its execution.
"""
import ast
import contextlib
import copy
import hashlib
import io
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace
from typing import Sequence
import zipfile

REG_SHA="381e5e4ff4576f77faad654d81a0816bb77ff32bba6e67c19d7c89880ec92b81"
HARD_REG_SHA="cf078dcf3a7a489ad045d1853902244a514032073cd8e35269a5bba175d34ce1"
R210_REG_SHA="2d78cd2754f9f307a94be56a391211d0fb4108f2c5bea7b9f0d7dbc789b102b6"
OLD_RESULT_SHA="c2382553c777d2ec511928d15fdc7c51557389ef0a88830c8c5f55ef4f826e63"
R2091_RESULT_SHA="729167f86894d5e2dd51aa469761abbda175c32c9f67a6a850237b83a4bbfd6c"
ARCHIVE_SHA="d8167d066184bb305967b13939fb6ddae70fd5b84a6d18d6443b06014d4cb77a"
MODULE_SHA="c653ae37c3e0a7be7892916d6a2617b778916e5f6a217c79c5dc305171891654"
GIT_PATH="/usr/local/bin/git"
GIT_SHA="97544cf49c1d8cd7e4963e396bea2b7a54c408992c7afbea6ecee013fe51a755"
PY_NUMPY="2.3.5"
COUNTS={"old":40,"middle":60,"new":30}
SUFFIX="binaryInputNCHWPacked.npy"
GIT_ENV={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":"/tmp","LC_ALL":"C",
         "GIT_CONFIG_NOSYSTEM":"1","GIT_CONFIG_GLOBAL":"/dev/null",
         "GIT_NO_REPLACE_OBJECTS":"1","GIT_OPTIONAL_LOCKS":"0","GIT_TERMINAL_PROMPT":"0",
         "GIT_NO_LAZY_FETCH":"1","GIT_PROTOCOL_FROM_USER":"0","GIT_ALLOW_PROTOCOL":"",
         "GIT_CONFIG_COUNT":"0"}
GIT_TRACE=[]
ALLOWED_GIT=set()
ROOT=None
OUT=None

class EntryError(RuntimeError):
    pass

def _need(cond,message):
    if not cond:
        raise EntryError(str(message))

def _sha(raw):
    return hashlib.sha256(raw).hexdigest()

def _read_fixed(path,expected,role):
    try:
        p=_canonical_path(str(path),role,"file")
        raw=p.read_bytes()
    except EntryError:
        raise
    except OSError as exc:
        raise EntryError("missing/unreadable "+role) from exc
    _need(_sha(raw)==expected,role+" fingerprint mismatch")
    return raw

def _canonical_path(value,role,kind):
    _need(type(value) is str and value.startswith("/") and value!="/" or
          role=="output root" and value=="/", "invalid "+role+" path")
    p=Path(value)
    _need(str(p)==value and ".." not in p.parts and p.resolve(strict=False)==p,
          "noncanonical "+role+" path")
    if kind=="file":
        _need(p.is_file(),"missing "+role)
    if kind=="dir":
        _need(p.is_dir(),"missing "+role)
    return p

def _overlap(a,b):
    return a==b or a.is_relative_to(b) or b.is_relative_to(a)

def _check_isolation(root,stage,out_root):
    # External launcher applies actual user/net/pid/mount namespaces and chroot.
    # Verify actual kernel properties again, rather than accepting a claim.
    _need(not Path("/workspace").exists(),"host workspace exposed")
    for p in (Path("/"),root,stage):
        _need(os.statvfs(p).f_flag & os.ST_RDONLY,"input or root mount not readonly")
    _need(not (os.statvfs(out_root).f_flag & os.ST_RDONLY),"output root not writable mount")
    status=Path("/proc/self/status").read_text()
    _need(re.search(r"^CapEff:\s+0+$",status,re.M) is not None,"effective capabilities not dropped")
    _need(re.search(r"^NoNewPrivs:\s+1$",status,re.M) is not None,"no_new_privs missing")
    routes=Path("/proc/net/route").read_text().splitlines()
    _need(len(routes)<=1,"network routes present")
    # Nonroutable TEST-NET address; verify actual netns blocks, never access a service.
    with socket.socket() as sock:
        sock.settimeout(1)
        _need(sock.connect_ex(("192.0.2.1",9))==101,"network is not demonstrably unreachable")

def _members(raw,expected):
    # Read only exact regular members; refuse duplicates/missing/extra files
    # other than the fixed original SHA256SUMS. Never unpack paths.
    try:
        with tarfile.open(fileobj=io.BytesIO(raw)) as t:
            names=t.getnames()
            _need(len(names)==len(set(names)),"duplicate archive member")
            regular={x.name for x in t.getmembers() if x.isfile()}
            _need(set(expected).issubset(regular),"missing archive member")
            _need(regular-set(expected)<= {"./SHA256SUMS"},"unregistered archive member")
            output={}
            for n,hsh in expected.items():
                member=t.getmember(n)
                _need(member.isfile(),"missing archive member")
                f=t.extractfile(member)
                _need(f is not None,"missing archive member")
                data=f.read()
                _need(_sha(data)==hsh,"archive member fingerprint mismatch")
                output[n]=data
            return output
    except EntryError:
        raise
    except (tarfile.TarError,KeyError,OSError) as exc:
        raise EntryError("invalid archive member") from exc

def _check_source(raw,expected,role="original source"):
    _need(_sha(raw)==expected,role+" fingerprint mismatch")
    return raw

def _git_allowed(reg):
    allowed=set()
    for info in (reg["origin"]["official"],reg["origin"]["fork"],reg["origin"]["candidate"],
                 *reg["origin"]["protected"].values()):
        key=info["ref"]+":"+info["path"]
        allowed.add(("show",key))
        allowed.add(("rev-parse",key))
    allowed.add(("rev-parse",reg["origin"]["candidate"]["ref"]+"^{tree}"))
    return allowed

def _read_git(repo,args,allowed):
    _need(type(args) is tuple and args in allowed,"Git query not whitelisted")
    _need(str(repo)==str(Path(repo).resolve()) and Path(repo).is_dir(),"pinned source repo missing")
    # Actual executable is preverified and resides on the read-only runtime mount.
    _need(_sha(Path(GIT_PATH).read_bytes())==GIT_SHA,"Git executable fingerprint")
    entry={"args":list(args),"executable":GIT_PATH,"source_read_only":True}
    GIT_TRACE.append(entry)
    print("R210_GIT_READ "+json.dumps(entry,sort_keys=True),file=sys.stderr,flush=True)
    try:
        p=subprocess.run([GIT_PATH,"--no-optional-locks","-C",str(repo),*args],
                         env=dict(GIT_ENV),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                         shell=False,check=True,timeout=10)
    except (subprocess.CalledProcessError,subprocess.TimeoutExpired,OSError) as exc:
        raise EntryError("pinned source unavailable") from exc
    _need(len(p.stdout)<=2*1024*1024,"Git output too large")
    return p.stdout

def git(*args):
    return _read_git(ROOT/"repo",args,ALLOWED_GIT)

def _source(info):
    key=info["ref"]+":"+info["path"]
    b=_check_source(git("show",key),info["sha256"])
    _need(len(b)==info["bytes"] and git("rev-parse",key).decode().strip()==info["oid"],
          "original source object mismatch")
    return b

def _write_checked(out_root,path,raw):
    p=Path(path)
    root=Path(out_root)
    _need(p.is_absolute() and p.resolve(strict=False)==p and p.is_relative_to(root) and p!=root,
          "output path escape")
    p.parent.mkdir(parents=True,exist_ok=True)
    _need(p.resolve(strict=False)==p and p.is_relative_to(root),"output path escape")
    flags=os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW
    with os.fdopen(os.open(p,flags,0o600),"wb") as f:
        f.write(raw)

def _preflight(argv):
    global ROOT,OUT,R,HARD_REG,OLD,R2091_OLD,O,F,C,before,DATA,ALLOWED_GIT
    global np,hardened,SCHEMA,RECEIPT_SCHEMA,PlanError,canonical,digest,plan_rows,preview_refs,verify_plan_and_preview
    _need(not sys.flags.optimize and __debug__,"optimized interpreter not permitted")
    _need(type(argv) is list and len(argv)==5 and all(type(a) is str and not a.startswith("-") for a in argv),
          "invalid argv contract")
    reg,root,hard,out_root,runid=argv
    _need(re.fullmatch(r"r210-[a-z0-9]{1,32}",runid) is not None,"invalid run id")
    ROOT=_canonical_path(root,"evidence root","dir")
    stage=Path(__file__).resolve().parent
    OUT_ROOT=_canonical_path(out_root,"output root","dir")
    _need(not _overlap(OUT_ROOT,ROOT) and not _overlap(OUT_ROOT,stage),"output root overlap")
    OUT=OUT_ROOT/runid
    _need(not os.path.lexists(OUT),"output run already exists")
    _check_isolation(ROOT,stage,OUT_ROOT)
    regpath=_canonical_path(reg,"registry","file")
    hardpath=_canonical_path(hard,"hard registry","file")
    _need(regpath==ROOT/"r209-registration/registration.json" and
          hardpath==ROOT/"r209_1-registration/registration.json","invalid registry path")
    R=json.loads(_read_fixed(regpath,REG_SHA,"registry"))
    HARD_REG=json.loads(_read_fixed(hardpath,HARD_REG_SHA,"hard registry"))
    _need(_sha((ROOT/"r210-registration/registration-v2.json").read_bytes())==R210_REG_SHA,
          "R210 registration fingerprint mismatch")
    OLD=json.loads(_read_fixed(ROOT/"r209-evidence/run1/result.json",OLD_RESULT_SHA,"prior result"))
    R2091_OLD=json.loads(_read_fixed(ROOT/"r209_1-evidence/run1/result.json",R2091_RESULT_SHA,"prior R209.1 result"))
    ar=_read_fixed(ROOT/"archives/KataTank_R203_Official_Shuffle_Exclusion_Independent.tar.gz",ARCHIVE_SHA,"archive")
    members=_members(ar,R["prior"]["original_fixture_members"])
    DATA={n:members["./dummy/"+n+".npz"] for n in ("old","middle","new","broken")}
    modpath=stage/"manifest_row_plan.py"
    _read_fixed(modpath,MODULE_SHA,"module")
    ALLOWED_GIT=_git_allowed(R)
    GIT_TRACE.clear()
    O,F,C=(_source(R["origin"][k]) for k in ("official","fork","candidate"))
    _need(F==C and F!=O,"original source relationship mismatch")
    # Validate protected source hashes with fixed Git before output or module import.
    before=_protected_before_import()
    import numpy as np
    _need(np.__version__==PY_NUMPY,"numpy version mismatch")
    spec=importlib.util.spec_from_file_location("_r210_fixed_manifest_module",modpath)
    _need(spec is not None and spec.loader is not None,"module import specification")
    hardened=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hardened)
    SCHEMA,RECEIPT_SCHEMA,PlanError=hardened.SCHEMA,hardened.RECEIPT_SCHEMA,hardened.PlanError
    canonical,digest=hardened.canonical,hardened.digest
    plan_rows,preview_refs,verify_plan_and_preview=hardened.plan_rows,hardened.preview_refs,hardened.verify_plan_and_preview
    _need(protected()==before,"protected source changed during preflight")
    # First runner-created output object, after full entry/source verification.
    OUT.mkdir(mode=0o700,exist_ok=False)

def _protected_before_import():
    info=R["origin"]
    ref=info["candidate"]["ref"]
    _need(git("rev-parse",ref+"^{tree}").decode().strip()==info["candidate_tree"],"protected baseline tree mismatch")
    result={}
    for p,s in info["protected"].items():
        raw=_source(s)
        result[p]=_sha(raw)
    return result


def protected():
    v=R["origin"]
    _need(git('rev-parse', v['candidate']['ref'] + '^{tree}').decode().strip() == v['candidate_tree'],"verified retained condition: git('rev-parse', v['candidate']['ref'] + '^{tree}').decode().strip() == v['candidate_tree']")
    proof={}
    for p,s in v["protected"].items():
        b=git("show",s["ref"]+":"+p)
        _need(digest(b) == s['sha256'] and len(b) == s['bytes'],"verified retained condition: digest(b) == s['sha256'] and len(b) == s['bytes']")
        _need(git('rev-parse', s['ref'] + ':' + p).decode().strip() == s['oid'],"verified retained condition: git('rev-parse', s['ref'] + ':' + p).decode().strip() == s['oid']")
        proof[p]=digest(b)
    actual=sorted(x.name for x in Path(__file__).resolve().parent.iterdir() if x.is_file())
    _need(actual == ['isolated_manifest_row_plan_runner.py', 'manifest_row_plan.py'],actual)
    return proof

def write(p,b):
    _write_checked(OUT,p,b)

def rec(ident,rel,sha,rows,start,kind="present",random=False):
    return dict(id=ident,path=rel,sha256=sha,rows=rows,row_key=SUFFIX,kind=kind,
                random=random,start=start,end=start+rows,receipt_path=None,receipt_sha256=None)

def receipt(root,r):
    r["receipt_path"]="receipts/"+r["id"]+".json"
    b=canonical(dict(schema=RECEIPT_SCHEMA,**{k:r[k] for k in ("id","path","sha256","rows","start","end")}))
    write(root/r["receipt_path"],b)
    r["receipt_sha256"]=digest(b)

def fixture(case,root):
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    A=case["missing_prefix"]
    # Artificial missing oldest prefix, authenticated by a synthetic test receipt,
    # not a claim that these rows ever existed in real training.
    if A:
        _need(A in (100, 140),'verified retained condition: A in (100, 140)')
        a=rec("synthetic_prior","source/archived-prior.npz",digest(b"R209_SYNTHETIC_PRIOR_100"),100,0,"missing")
        receipt(root,a);rows.append(a)
    if A==140:
        a=rec("old","source/old.npz",digest(DATA["old"]),40,100,"missing")
        receipt(root,a);rows.append(a)
    start=A
    for n in case["present"]:
        rel=("source/random/tdata/" if n in case["random"] else "source/")+n+".npz"
        p=root/rel
        write(p,DATA[n])
        idx=["old","middle","new"].index(n)
        os.utime(p,(100+idx,100+idx))
        rr=rec(n,rel,digest(DATA[n]),COUNTS[n],start,random=n in case["random"])
        rows.append(rr);start=rr["end"]
    out=dict(schema=SCHEMA,offset=A,records=rows,excludes=list(case["excludes"]),min_rows=case["min_rows"],
             max_rows=case["max_rows"],exponent=case["exponent"],expand=case["expand"],scale=case["scale"],
             seed=case["seed"],keep_rows=case["keep_rows"])
    write(root/"manifest.json",canonical(out))
    return out

# Independent original oracle: reuse source AST functions/statement slices, not
# the new planner or its calculation. Sequential header calls replace only pool.
class Refused(Exception):pass
def stop(_):raise Refused()
def f(tree,n):
    return next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==n)
def _ast_main(tree):
    return next(x for x in tree.body if isinstance(x,ast.If) and "__main__" in ast.unparse(x.test)).body
def ix(m,fn):return next(i for i,x in enumerate(m) if fn(x))
def assign(x,n):return isinstance(x,ast.Assign) and any(ast.unparse(y)==n for y in x.targets)
def w(x,s):return isinstance(x,ast.With) and s in ast.unparse(x.items[0].context_expr)
def exe(nodes,env,tag):exec(compile(ast.Module(body=nodes,type_ignores=[]),tag,"exec"),env)
def original_env(src):
    tree=ast.parse(src.decode("utf-8"))
    e=dict(np=np,zipfile=zipfile,math=math,os=os,time=time,TimeStuff=lambda *_:contextlib.nullcontext(),
           sys=SimpleNamespace(exit=stop))
    names=["is_temp_npz_like","get_numpy_npz_headers","compute_num_rows","compute_desired_num_rows"]
    if src==O:names+=["compute_num_rows_of_excluded"]
    exe([f(tree,k) for k in names],e,"pinned original helper")
    return tree,e

def oracle(src,folder,excludes,params,skip=None):
    tree,e=original_env(src)
    m=_ast_main(tree);a=ix(m,lambda x:assign(x,"all_files"));b=ix(m,lambda x:w(x,"Finding files"))
    e.update(dirs=[str(folder)],summary_data_by_dirpath={},exclude_set=set(map(str,excludes)),exclude_basename=False)
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):
        exe(m[a:b+1],e,"actual original scan")
        allfiles=e["all_files"]
        allfiles.sort(key=lambda x:x[1])
        found=[e["compute_num_rows"](x) for x in e["files_with_unknown_num_rows"]]
        found += [e["compute_num_rows_of_excluded"](x) for x in e.get("excluded_files_with_unknown_num_rows",[])]
        counts=dict(found)
        e["all_files"]=[(x[0],x[1],counts[x[0]]) if len(x)<3 else x for x in allfiles]
        a=ix(m,lambda x:assign(x,"num_rows_total"));b=ix(m,lambda x:w(x,"Processing found files"))
        c=ix(m,lambda x:isinstance(x,ast.Expr) and ast.unparse(x.value)=="all_files.reverse()")
        d=ix(m,lambda x:w(x,"Computing desired rows"))
        e.update(min_rows=params["min_rows"],add_to_data_rows=params["offset"],max_rows=params["max_rows"],
                 taper_window_exponent=params["exponent"],expand_window_per_row=params["expand"],
                 taper_window_scale=params["scale"],skip_mtime_range_start=skip[0] if skip else None,
                 skip_mtime_range_end=skip[1] if skip else None)
        exe(m[a:b+1],e,"actual original count")
        avail=e["num_rows_total"]-e.get("num_rows_excluded",0)
        guardstart=ix(m,lambda x:assign(x,"num_rows_available")) if src==O else ix(m,lambda x:isinstance(x,ast.If) and ast.unparse(x.test)=="num_rows_total <= 0")
        try:exe(m[guardstart:c],e,"actual original guards")
        except Refused:
            return dict(refused=True,total=e["num_rows_total"],available=avail,log=buf.getvalue())
        exe(m[c:d+1],e,"actual original select")
    # Original source prints each of these small fixture intervals (stride=1).
    # Extract actual endpoints, independent of candidate's pointer arithmetic.
    im={}
    for line in buf.getvalue().splitlines():
        match=re.fullmatch(r"Using: (.*) \((-?\d+)-(-?\d+)\) \(\d+/\d+ desired rows\)",line)
        if match:im[match[1]]=[int(match[2]),int(match[3])]
    return dict(total=e["num_rows_total"],excluded=e.get("num_rows_excluded",0),available=avail,
      counted=e["num_usable_rows"](),desired=e["desired_num_rows"],used=e["num_rows_used"],
      range=[e["min_start_row"],e["max_end_row"]],
      selected=[[Path(p).stem,n,im[p]] for p,n in e["desired_input_files"]],
      log=buf.getvalue(),actual_counted_file_headers=[[Path(p).stem,n] for p,n in found])

def original_preview(src,selected,seed,keep):
    # Exact original AST seeded as the legacy VerifiedWindow path does.
    tree=ast.parse(src.decode("utf-8"))
    en={"np":SimpleNamespace(ndarray=np.ndarray,random=np.random.RandomState(seed)),"Sequence":Sequence}
    exe([f(tree,k) for k in ("assert_batch_dim_matches","joint_shuffle_take_first_n")],en,"original preview")
    rows=[[sid,row] for sid,n,_ in selected for row in range(n)]
    counts=len(rows)
    wanted=min(keep,counts) if keep is not None else counts
    perm=en["joint_shuffle_take_first_n"](wanted,[np.arange(counts,dtype=np.int64)])[0]
    return [rows[int(x)] for x in perm]

def metrics(p):
    return {k:p[k] for k in ("total","excluded","available","counted","desired","used","range","selected")}

def runplan(m,root,src=None,expect=None):
    src=O if src is None else src
    raw=canonical(m)
    return plan_rows(raw,expect if expect is not None else digest(raw),root,src)

def verify(m,root,plan,prev,src=None,expect=None):
    src=O if src is None else src
    raw=canonical(m)
    return verify_plan_and_preview(raw,expect if expect is not None else digest(raw),root,src,plan,prev)

def rejections():
    tests=[]
    base=R["positive_cases"][1];p4=R["positive_cases"][3]
    for spec in R["negative_cases"]:
        name=spec["id"];want=spec["expected_reason"]
        case=p4 if name in ("N09_DUPLICATE_MISSING_ID","N35_HISTORICAL_PREFIX_IDENTITY_COLLISION") else base
        root=OUT/"negative_fixtures"/name
        m=fixture(case,root)
        original_sha=digest(canonical(m))
        rs={x["id"]:x for x in m["records"]}
        src=O;expect=None;plan=None;prev=None;operation="plan"
        if name.startswith("N01_"):m["excludes"]=[x["id"] for x in m["records"] if x["kind"]=="present"]
        elif name.startswith("N02_"):m.update(min_rows=80,max_rows=None)
        elif name.startswith("N03_"):rs["middle"]["id"]="old"
        elif name.startswith("N04_"):m["excludes"]=["middle","middle"]
        elif name.startswith("N05_"):m["excludes"]=["absent"]
        elif name.startswith("N06_"):rs["old"]["sha256"]="0"*64
        elif name.startswith("N07_"):
            rs["old"]["rows"]=41;rs["old"]["end"]+=1
            for n in ("middle","new"):rs[n]["start"]+=1;rs[n]["end"]+=1
        elif name.startswith("N08_"):write(root/rs["synthetic_prior"]["path"],DATA["old"])
        elif name.startswith("N09_"):rs["old"]["id"]="synthetic_prior"
        elif name.startswith("N10_"):m["offset"]=100.0
        elif name.startswith("N11_"):m["offset"]=-1
        elif name.startswith("N12_"):m["offset"]=101
        elif name.startswith("N13_"):rs["middle"]["kind"]="missing"
        elif name.startswith("N14_"):rs["new"]["kind"]="missing"
        elif name.startswith("N15_"):rs["old"]["start"]+=1
        elif name.startswith("N16_"):rs["old"]["end"]+=1
        elif name.startswith("N17_"):
            write(root/rs["middle"]["path"],DATA["broken"])
            rs["middle"]["sha256"]=digest(DATA["broken"])
        elif name.startswith("N18_"):write(root/rs["synthetic_prior"]["receipt_path"],b"{}")
        elif name.startswith("N19_"):expect="0"*64
        elif name[:3] in ("N20","N21","N22","N23","N24","N25"):
            operation="verify";plan=runplan(m,root);prev=preview_refs(canonical(m),digest(canonical(m)),root,O,plan)
            if name.startswith("N20_"):prev["refs"][0]=["middle",0]
            elif name.startswith("N21_"):prev["refs"][0]=[prev["refs"][0][0],(prev["refs"][0][1]+1)%COUNTS[prev["refs"][0][0]]]
            elif name.startswith("N22_"):prev["seed"]+=1
            elif name.startswith("N23_"):prev["refs"][0],prev["refs"][1]=prev["refs"][1],prev["refs"][0]
            elif name.startswith("N24_"):prev["refs"].pop();prev["refs"].append(copy.deepcopy(prev["refs"][0]))
            elif name.startswith("N25_"):plan["selected"][0][2][0]+=1
        elif name.startswith("N26_"):src=O+b"\n"
        elif name.startswith("N27_"):m["skip_mtime"]=[101,101]
        elif name.startswith("N28_"):m["go_history_mask"]=True
        elif name.startswith("N29_"):rs["middle"]["path"]=rs["old"]["path"]
        elif name.startswith("N30_"):(root/rs["synthetic_prior"]["receipt_path"]).unlink()
        elif name.startswith("N31_"):rs["old"]["row_key"]="seat.npy"
        elif name.startswith("N32_"):m["offset"]+=60
        elif name.startswith("N33_"):rs["old"]["rows"]=40.0
        elif name.startswith("N34_"):rs["synthetic_prior"]["start"]+=1
        elif name.startswith("N35_"):
            rs["synthetic_prior"]["path"]=rs["old"]["path"]
            receipt(root,rs["synthetic_prior"])
        elif name.startswith("N36_"):m["seed"]+=1;expect=original_sha
        else:raise AssertionError(name)
        # Keep exact mutated bytes and mutated claimed output for replay.
        write(root/"mutated_manifest.json",canonical(m))
        if plan is not None:
            write(root/"claimed_plan.json",canonical(plan));write(root/"claimed_preview.json",canonical(prev))
        err=None
        try:
            if operation=="plan":runplan(m,root,src,expect)
            else:verify(m,root,plan,prev,src,expect)
        except PlanError as exc:err=str(exc)
        success=err is not None and want in err
        tests.append(dict(id=name,expected=want,actual=err,pass_=success,operation=operation,
                          mutated_manifest_sha256=digest(canonical(m)),expected_manifest_sha256=expect or digest(canonical(m)),
                          source_sha256=digest(src),claimed_plan_sha256=digest(canonical(plan)) if plan is not None else None,
                          claimed_preview_sha256=digest(canonical(prev)) if prev is not None else None))
        print(name,"PASS" if success else "FAIL",err,flush=True)
    return tests

def supplemental_contract():
    """Small separate checks of predeclared schema/path restrictions; no substitute for fixed 36."""
    cases=[]
    def run(name,fn,reason):
        err=None
        try:fn()
        except PlanError as exc:err=str(exc)
        cases.append(dict(id=name,expected=reason,actual=err,pass_=err is not None and reason in err))
    case=R["positive_cases"][1]
    for name in ("S01_BOOL_OFFSET","S02_DUPLICATE_JSON","S03_DUPLICATE_ZIP","S04_TRAVERSAL"):
        root=OUT/"supplemental_fixtures"/name;m=fixture(case,root);rs={x["id"]:x for x in m["records"]}
        if name=="S01_BOOL_OFFSET":
            m["offset"]=True;run(name,lambda:runplan(m,root),"offset must be nonnegative integer")
        elif name=="S02_DUPLICATE_JSON":
            raw=canonical(m);raw=b'{"offset":100,'+raw[1:]
            write(root/"mutated_manifest.bin",raw)
            run(name,lambda:plan_rows(raw,digest(raw),root,O),"duplicate JSON key")
        elif name=="S03_DUPLICATE_ZIP":
            import warnings
            p=root/rs["old"]["path"]
            with zipfile.ZipFile(p,"a") as z:
                payload=z.read(SUFFIX)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore");z.writestr(SUFFIX,payload)
            rs["old"]["sha256"]=digest(p.read_bytes())
            run(name,lambda:runplan(m,root),"duplicate ZIP member")
        elif name=="S04_TRAVERSAL":
            rs["old"]["path"]="../old.npz"
            run(name,lambda:runplan(m,root),"noncanonical relative path")
        write(root/"mutated_manifest.json",canonical(m))
    return cases

def hardening_rejections():
    """Execute preregistered R209.1 boundary negatives; old fixture results
    unchanged. Private trap checks array allocation did not occur, and static
    inspection confirms guard precedes the reference list comprehension.
    """
    result=[]
    case=R["positive_cases"][0]
    for spec in HARD_REG["hardening_negatives"]:
        name=spec["id"];want=spec["expected"]
        root=OUT/"hardening_fixtures"/name;m=fixture(case,root)
        rs={x["id"]:x for x in m["records"]}
        actual=runplan(m,root);claim=copy.deepcopy(actual)
        path="public";trap_calls=[];use_trap=False;expect=None;old_call=False
        if name.startswith("H01_"):old_call=True
        elif name.startswith("H02_"):claim["used"]=1
        elif name.startswith("H03_"):path="private";use_trap=True;claim["used"]=1
        elif name.startswith("H04_"):
            path="private";use_trap=True;count=hardened.MAX_PREVIEW_ROWS+1
            claim["selected"]=[["oversized",count,[0,count]]];claim["used"]=count
        elif name.startswith("H05_"):
            path="private";use_trap=True;count=hardened.MAX_PREVIEW_ROWS+1
            claim["selected"]=[["oversized",count,[0,count]]];claim["used"]=1
        elif name.startswith("H06_"):
            path="private";use_trap=True;claim["selected"]=[["boolean",True,[0,1]]];claim["used"]=1
        elif name.startswith("H07_"):path="plan";rs["old"]["row_key"]=[]
        elif name.startswith("H08_"):path="plan";rs["old"]["row_key"]={}
        elif name[:3] in ("H09","H10","H11","H12","H13"):
            path="plan";rec=rs["synthetic_prior"];rp=root/rec["receipt_path"]
            raw=rp.read_bytes();p=json.loads(raw)
            if name.startswith("H09_"):p["start"]=False;raw=canonical(p)
            elif name.startswith("H10_"):p["start"]=0.0;raw=canonical(p)
            elif name.startswith("H11_"):raw=b'{"start":0,'+raw[1:]
            elif name.startswith("H12_"):raw=json.dumps(p,indent=2,sort_keys=True).encode()
            elif name.startswith("H13_"):p["rows"]=99;raw=canonical(p)
            write(rp,raw);rec["receipt_sha256"]=digest(raw)
        elif name.startswith("H14_"):claim["selected"][0][2][0]+=1
        elif name.startswith("H15_"):claim["seed"]+=1
        elif name.startswith("H16_"):expect="0"*64
        elif name.startswith("H17_"):
            path="private";use_trap=True;claim["selected"].append(copy.deepcopy(claim["selected"][0]));claim["used"]+=claim["selected"][0][1]
        elif name.startswith("H18_"):
            path="private";use_trap=True;claim["selected"][0][2][1]+=1
        else:raise AssertionError(name)
        raw=canonical(m);write(root/"mutated_manifest.json",raw)
        write(root/"claimed_plan.json",canonical(claim))
        expect=expect or digest(raw)
        prior_arange=hardened.np.arange
        def trap(*args,**kwargs):
            trap_calls.append("arange reached")
            raise AssertionError("preallocation trap reached")
        if use_trap:hardened.np.arange=trap
        err=None
        try:
            if old_call:preview_refs(claim,O)
            elif path=="private":hardened._preview_verified_plan(claim,O)
            elif path=="plan":plan_rows(raw,expect,root,O)
            else:preview_refs(raw,expect,root,O,claim)
        except PlanError as exc:err=str(exc)
        finally:
            if use_trap:hardened.np.arange=prior_arange
        passed=err is not None and want in err and not trap_calls
        result.append(dict(id=name,expected=want,actual=err,pass_=passed,operation=path,
                  allocation_trap_armed=use_trap,allocation_calls=len(trap_calls),
                  mutated_manifest_sha256=digest(raw),expected_manifest_sha256=expect,
                  claimed_plan_sha256=digest(canonical(claim))))
        print(name,"PASS" if passed else "FAIL",err,"trap",len(trap_calls),flush=True)
    return result

def historical_equivalence(positives,historical,negatives,supplemental,caveats):
    # Original 52 fixed and auxiliary outputs preserved, excluding only source
    # oracle log hashes whose absolute fixture path belongs to this new stage.
    def exact_subset(a,b,skip):
        _need(len(a) == len(b),'verified retained condition: len(a) == len(b)')
        return all({k:v for k,v in x.items() if k not in skip}==
                   {k:v for k,v in y.items() if k not in skip} for x,y in zip(a,b))
    facts={"positive":exact_subset(positives,OLD["positive_cases"],{"oracle_sha256"}),
           "historical":exact_subset(historical,OLD["historical_cases"],{"oracle_sha256"}),
           "negatives":negatives==OLD["negative_cases"],
           "supplemental":supplemental==OLD["supplemental_schema_cases"],
           "original_caveats":caveats==OLD["original_caveats"]}
    # Fixed original source/manifest/plan/preview and original-ref order
    # digests are included in the positive equality, not just counts.
    _need(all(facts.values()),facts)
    return facts

def main_run():
    positives=[];historical=[];caveats={};all_pass=True
    for case in R["positive_cases"]:
        name=case["id"];root=OUT/"positive_fixtures"/name;m=fixture(case,root)
        selected=[root/x["path"] for x in m["records"] if x["id"] in m["excludes"]]
        oracle_result=oracle(O,root/"source",selected,m)
        actual=runplan(m,root);preview=preview_refs(canonical(m),digest(canonical(m)),root,O,actual)
        expected_preview=original_preview(O,oracle_result["selected"],m["seed"],m["keep_rows"])
        expected_old_preview=original_preview(F,oracle_result["selected"],m["seed"],m["keep_rows"])
        expected=case["expected"]
        passed=(metrics(actual)==metrics(oracle_result)==expected and
                preview["refs"]==expected_preview==expected_old_preview and
                verify(m,root,actual,preview)==(actual,preview))
        if name=="P3_UNCAPPED":
            old=oracle(F,root/"source",selected,m)
            _need(old['desired'] == 40 and old['total'] == 70,"verified retained condition: old['desired'] == 40 and old['total'] == 70")
        if name=="P7_LEGACY_ZERO_OFFSET":
            # Run only old selector function AST with old original helper, no
            # importing or re-executing its training/search/data path.
            source=C;raw=git("show",R["origin"]["candidate"]["ref"]+":katatank/training_window.py")
            astree=ast.parse(raw.decode("utf-8"))
            _,e0=original_env(F)
            en={"math":math,"upstream":lambda _:{"compute_desired_num_rows":e0["compute_desired_num_rows"]}}
            exe([f(astree,"select_window")],en,"existing immutable legacy selector")
            ids,desired,used=en["select_window"]([40,60,30],20,50,1.,1.,None)
            expected_ids=[["old","middle","new"][i] for i in ids]
            _need([r[0] for r in actual['selected']] == expected_ids and desired == actual['desired'] and (used == actual['used']),"verified retained condition: [r[0] for r in actual['selected']] == expected_ids and desired == actual['desired'] and (used == actual['used'])")
            caveats["legacy_zero_offset"]=dict(selected_indices=ids,selected=expected_ids,desired=desired,used=used,
                      old_seeded_40_order_sha256=digest(canonical(expected_old_preview)),
                      new_seeded_40_order_sha256=digest(canonical(preview["refs"])),equal=True)
        write(root/"plan.json",canonical(actual));write(root/"preview.json",canonical(preview))
        write(root/"oracle.json",canonical(oracle_result))
        positives.append(dict(id=name,pass_=passed,actual=metrics(actual),expected=expected,
                   oracle=metrics(oracle_result),plan_sha256=digest(canonical(actual)),preview_sha256=digest(canonical(preview)),
                   oracle_sha256=digest(canonical(oracle_result)),manifest_sha256=digest(canonical(m)),
                   original_ref_order_sha256=digest(canonical(expected_preview)),n_preview=len(preview["refs"])))
        print(name,"PASS" if passed else "FAIL",metrics(actual),flush=True)
    # Four actual historical old/live, readable/excluded cases with original
    # corrupt NPZ physically present, faithfully rerun pinned original scanner.
    for key,src in (("old",F),("live",O)):
        for exclude_mid in (False,True):
            name=key+("_excluded" if exclude_mid else "_all_readable")
            root=OUT/"historical_fixtures"/name;root.mkdir(parents=True,exist_ok=False)
            for i,n in enumerate(("old","middle","new","broken")):
                write(root/(n+".npz"),DATA[n]);os.utime(root/(n+".npz"),(100+i,100+i))
            ex=[root/"broken.npz"]+([root/"middle.npz"] if exclude_mid else [])
            params=dict(offset=100,min_rows=20,max_rows=50,exponent=1.,expand=1.,scale=None)
            actual=oracle(src,root,ex,params)
            original=R["prior_archive_expected"][name]["result"]
            expected={k:original[k] for k in ("total","excluded","available","counted","desired","used","range")}
            expected["selected"]=[[Path(x[0]).stem,x[1]] for x in original["selected"]]
            aa=metrics(actual);aa["selected"]=[x[:2] for x in aa["selected"]]
            pass_=aa==expected
            write(root/"oracle.json",canonical(actual))
            historical.append(dict(id=name,actual=aa,expected=expected,pass_=pass_,oracle_sha256=digest(canonical(actual))))
            print("historical",name,"PASS" if pass_ else "FAIL",flush=True)
    # Three original, permissive arithmetic caveats: missing middle rebased as
    # prefix (NOT an authenticated prefix), readable exclusion double count, and
    # skip_mtime not a true exclusion.
    root=OUT/"historical_fixtures"/"original_caveats";root.mkdir(parents=True)
    for i,n in enumerate(("old","middle","new","broken")):
        p=root/(n+".npz");write(p,DATA[n]);os.utime(p,(100+i,100+i))
    params=dict(offset=160,min_rows=20,max_rows=50,exponent=1.,expand=1.,scale=None)
    double=oracle(O,root,[root/"middle.npz",root/"broken.npz"],params)
    _need(double['range'] == R['historical_caveats']['double_count_original'] and double['excluded'] == 60,"verified retained condition: double['range'] == R['historical_caveats']['double_count_original'] and double['excluded'] == 60")
    params["offset"]=100
    skip=oracle(O,root,[root/"broken.npz"],params,skip=(101,101))
    _need(skip['range'] == R['historical_caveats']['skip_mtime_original'] and skip['excluded'] == 0,"verified retained condition: skip['range'] == R['historical_caveats']['skip_mtime_original'] and skip['excluded'] == 0")
    (root/"middle.npz").unlink();params["offset"]=160
    missing=oracle(O,root,[root/"broken.npz"],params)
    _need(missing['range'] == R['historical_caveats']['missing_offset_original'] and missing['total'] == 70,"verified retained condition: missing['range'] == R['historical_caveats']['missing_offset_original'] and missing['total'] == 70")
    caveats["original_double_count_permissive"]=metrics(double)
    caveats["original_skip_mtime_distinct"]=metrics(skip)
    caveats["removed_middle_not_prefix_proof"]=metrics(missing)
    write(root/"caveats.json",canonical(caveats))
    negatives=rejections()
    supplemental=supplemental_contract()
    equivalence=historical_equivalence(positives,historical,negatives,supplemental,caveats)
    hardening=hardening_rejections()
    after=protected()
    _need(before == after,'verified retained condition: before == after')
    all_pass=all(x["pass_"] for x in (positives+historical+negatives+supplemental+hardening))
    result={ "scope":"R209.1 authenticated preview/interface repair, exact prior R209 semantics fixture only, no real training/game/deployment or production integration",
             "status":"PASS" if all_pass else "FAIL","registration_sha256":REG_SHA,
            "hardening_registration_sha256":HARD_REG_SHA,
            "prior_r209_result_sha256":OLD_RESULT_SHA,
            "prior_r209_semantics_equal":equivalence,"hardening_cases":hardening,
            "origin":R["origin"],"protected_old_bytes_unchanged":before==after,
            "positive_cases":positives,"historical_cases":historical,"original_caveats":caveats,
            "negative_cases":negatives,"supplemental_schema_cases":supplemental,
            "counts":{"positive_pass":sum(x["pass_"] for x in positives),"positive_total":len(positives),
                      "historical_pass":sum(x["pass_"] for x in historical),"historical_total":len(historical),
                      "negative_pass":sum(x["pass_"] for x in negatives),"negative_total":len(negatives),
                       "supplemental_pass":sum(x["pass_"] for x in supplemental),"supplemental_total":len(supplemental),
                      "hardening_pass":sum(x["pass_"] for x in hardening),"hardening_total":len(hardening),
                      "trap_cases":sum(x["allocation_trap_armed"] for x in hardening),
                      "allocation_calls":sum(x["allocation_calls"] for x in hardening)},
            "code_sha256":{"manifest_row_plan.py":digest(Path(__file__).with_name("manifest_row_plan.py").read_bytes()),
                           "isolated_manifest_row_plan_runner.py":digest(Path(__file__).read_bytes())},
            "new_natural_games":0,"search_calls":0,"optimizer_steps":0,"deployment":False,"promotion":False}
    result["r210_registration_sha256"]=R210_REG_SHA
    result["runner_interface"]="isolated-explicit-entry-v1"
    result["input_git_queries"]=list(GIT_TRACE)
    result["prior_r2091_result_sha256"]=R2091_RESULT_SHA
    prior=R2091_OLD
    _need(result["counts"]==prior["counts"],"R209.1 fixture count changed")
    _need(result["hardening_cases"]==prior["hardening_cases"],"R209.1 interface outcomes changed")
    _need(result["prior_r209_semantics_equal"]==prior["prior_r209_semantics_equal"],"R209.1 prior equivalence changed")
    for current,former in zip(result["positive_cases"],prior["positive_cases"]):
        _need({k:v for k,v in current.items() if k!="oracle_sha256"}=={k:v for k,v in former.items() if k!="oracle_sha256"},"R209.1 positive changed")
    result["prior_r2091_semantics_equal"]=True
    result["scope"]="R210 isolated runner entry, same R209.1 fixed semantic fixtures; no training/game/deployment"
    write(OUT/"result.json",canonical(result))
    print(json.dumps(result["counts"],sort_keys=True),result["status"],flush=True)
    return 0 if all_pass else 1


def main(argv=None):
    args=list(sys.argv[1:]) if argv is None else argv
    try:
        _preflight(args)
        return main_run()
    except EntryError as exc:
        print("R210_REJECT "+str(exc),file=sys.stderr,flush=True)
        return 2

if __name__=="__main__":
    sys.exit(main())
