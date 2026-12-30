"""Opt-in, storage-only KataGo row planner.

No integration with the trainer/default window, game or evaluator. Caller must
provide a separately trusted manifest digest and authenticated prior receipts.
The digest is not an independent authority by itself. No full CLI parity claim.
"""
import ast
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Sequence
import zipfile

import numpy as np

SCHEMA = "katatank-manifest-row-plan-v1"
RECEIPT_SCHEMA = "katatank-missing-prefix-receipt-v1"
SOURCE_PINS = frozenset({
    "651ea7499001aea35d1c2c7a101d61520d7d8a9b2b890f17d934f4e23133725d",
    "e8dc0c8ae84ebd595066c5befe11cf366cfaddfb993cc843bc2400681f2fbb2b",
})
# Ref previews deliberately bounded; planning itself is compact O(shards).
MAX_PREVIEW_ROWS = 100_000
MANIFEST_KEYS = frozenset(("schema","offset","records","excludes","min_rows","max_rows",
                          "exponent","expand","scale","seed","keep_rows"))
RECORD_KEYS = frozenset(("id","path","sha256","rows","row_key","kind","random","start","end",
                       "receipt_path","receipt_sha256"))
RECEIPT_KEYS = frozenset(("schema","id","path","sha256","rows","start","end"))
ROW_KEYS = frozenset(("binaryInputNCHWPacked.npy","seat.npy"))

class PlanError(ValueError):
    """Strict scope or integrity failure. No plan or references admitted."""

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")

def _require(cond,message):
    if not cond:
        raise PlanError(message)

def _hex64(value):
    return type(value) is str and len(value)==64 and all(c in "0123456789abcdef" for c in value)

def _pairs(items):
    result={}
    for k,v in items:
        _require(k not in result,"duplicate JSON key")
        result[k]=v
    return result

def _json(raw):
    try:
        obj=json.loads(raw,object_pairs_hook=_pairs,
                       parse_constant=lambda s: (_ for _ in ()).throw(PlanError("nonfinite JSON")))
        _require(canonical(obj)==raw,"noncanonical JSON")
        return obj
    except PlanError:
        raise
    except (ValueError,TypeError,UnicodeError,OverflowError) as exc:
        raise PlanError("invalid JSON") from exc

def _original(source_bytes,seed):
    _require(type(source_bytes) is bytes and digest(source_bytes) in SOURCE_PINS,
             "original shuffle source fingerprint")
    text=source_bytes.decode("utf-8")
    tree=ast.parse(text)
    # Both pinned versions have these same AST definitions; no other original
    # module top-level statement or unrelated helper is executed.
    np_proxy=SimpleNamespace(ndarray=np.ndarray,random=np.random.RandomState(seed))
    env={"np":np_proxy,"Sequence":Sequence}
    for name in ("assert_batch_dim_matches","joint_shuffle_take_first_n","compute_desired_num_rows"):
        nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name]
        _require(len(nodes)==1,"original shuffle function identity")
        exec(compile(ast.Module(body=nodes,type_ignores=[]),"<pinned-shuffle>","exec"),env)
    return env

def _real_path(root,relative):
    _require(type(relative) is str and relative and "\\" not in relative,
             "noncanonical relative path")
    p=PurePosixPath(relative)
    _require(not p.is_absolute() and p.as_posix()==relative and
             all(x not in ("",".","..") for x in p.parts) and bool(p.parts),
             "noncanonical relative path")
    path=root.joinpath(*p.parts)
    # Strict opt-in mode rejects aliases and symlink path components; a source
    # registry is not a filesystem directory-discovery interface.
    _require(path.resolve()==path,"noncanonical relative path")
    return path

def _positive_int(n):
    return type(n) is int and n>0

def _params(m):
    _require(type(m["offset"]) is int and m["offset"]>=0,"offset must be nonnegative integer")
    _require(_positive_int(m["min_rows"]),"invalid min_rows")
    _require(m["max_rows"] is None or (_positive_int(m["max_rows"]) and
             m["max_rows"]>=m["min_rows"]),"invalid max_rows")
    for k in ("exponent","expand","scale"):
        if k=="scale" and m[k] is None:continue
        v=m[k]
        _require(type(v) in (float,int) and math.isfinite(v) and v>0,"invalid window parameter")
    _require(type(m["seed"]) is int and 0<=m["seed"]<2**32,"invalid seed")
    _require(m["keep_rows"] is None or _positive_int(m["keep_rows"]),"invalid keep_rows")

def _file_count(path,expected_sha,row_key):
    # Hash and header read the same open file. This is provenance checking
    # against a trusted digest, not a guarantee against concurrent malicious
    # modification of an open file or malicious replacement of the trust root.
    try:
        with path.open("rb") as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1024*1024),b""):
                h.update(block)
            _require(h.hexdigest()==expected_sha,"storage fingerprint")
            f.seek(0)
            with zipfile.ZipFile(f) as z:
                names=z.namelist()
                _require(len(names)==len(set(names)),"row header mismatch: duplicate ZIP member")
                _require(row_key in names,"row header mismatch: unreadable/missing row header")
                with z.open(row_key) as q:
                    magic=np.lib.format.read_magic(q)
                    if magic==(1,0):
                        shape,_,dtype=np.lib.format.read_array_header_1_0(q)
                    elif magic==(2,0):
                        shape,_,dtype=np.lib.format.read_array_header_2_0(q)
                    else:
                        raise PlanError("row header mismatch: unsupported NPY version")
                    _require(not dtype.hasobject and len(shape)>=1 and _positive_int(shape[0]),
                             "row header mismatch")
                    return shape[0]
    except PlanError:
        raise
    except (OSError,ValueError,TypeError,EOFError,KeyError,zipfile.BadZipFile) as exc:
        raise PlanError("row header mismatch: unreadable/missing row header") from exc

def _receipt(root,rec):
    p=_real_path(root,rec["receipt_path"])
    try: raw=p.read_bytes()
    except OSError as exc:raise PlanError("prefix receipt missing") from exc
    _require(_hex64(rec["receipt_sha256"]) and digest(raw)==rec["receipt_sha256"],
             "prefix receipt mismatch")
    v=_json(raw)
    expected={"schema":RECEIPT_SCHEMA,**{k:rec[k] for k in RECEIPT_KEYS if k!="schema"}}
    _require(type(v) is dict and set(v)==RECEIPT_KEYS and raw==canonical(expected),"prefix receipt mismatch")

def _validated(raw,expected_sha,root):
    _require(type(raw) is bytes and _hex64(expected_sha) and digest(raw)==expected_sha,
             "manifest fingerprint")
    m=_json(raw)
    _require(type(m) is dict and set(m)==MANIFEST_KEYS,"unsupported manifest option")
    _require(m["schema"]==SCHEMA,"unsupported manifest schema")
    _params(m)
    _require(type(m["records"]) is list and bool(m["records"]),"empty records")
    _require(type(m["excludes"]) is list and all(type(x) is str for x in m["excludes"]),
             "invalid exclusions")
    excluded=set(m["excludes"])
    _require(len(excluded)==len(m["excludes"]),"duplicate exclusion")
    root=Path(root).resolve(strict=True)
    ids=set();paths=set();receipts=set();offset=0;cursor=0;seen_present=False
    present=[]
    for rec in m["records"]:
        _require(type(rec) is dict and set(rec)==RECORD_KEYS,"invalid record schema")
        ident=rec["id"]
        _require(type(ident) is str and ident and ident not in ids,"duplicate identity")
        ids.add(ident)
        p=_real_path(root,rec["path"])
        _require(p not in paths and p not in receipts,"duplicate path")
        paths.add(p)
        _require(_hex64(rec["sha256"]),"storage fingerprint")
        _require(_positive_int(rec["rows"]),"row count must be positive integer")
        _require(type(rec["start"]) is int and type(rec["end"]) is int and
                 rec["start"]==cursor and rec["end"]==cursor+rec["rows"],"interval mismatch")
        cursor=rec["end"]
        _require(type(rec["random"]) is bool and type(rec["row_key"]) is str and rec["row_key"] in ROW_KEYS,"row header mismatch")
        _require(rec["kind"] in ("present","missing"),"invalid record kind")
        if rec["kind"]=="missing":
            _require(not seen_present,"missing must precede all present")
            _require(not p.exists(),"missing file is present")
            rp=_real_path(root,rec["receipt_path"])
            _require(rp not in paths and rp not in receipts,"duplicate path")
            receipts.add(rp)
            _receipt(root,rec)
            offset+=rec["rows"]
        else:
            seen_present=True
            _require(rec["receipt_path"] is None and rec["receipt_sha256"] is None,
                     "unexpected present receipt")
            # Count even present excluded shards, but never sample excluded refs.
            _require(_file_count(p,rec["sha256"],rec["row_key"])==rec["rows"],"row header mismatch")
            present.append(rec)
    _require(offset==m["offset"],"offset/prefix mismatch")
    _require(excluded.issubset({x["id"] for x in present}),"unknown exclusion")
    return m,present,excluded

def plan_rows(manifest_bytes,expected_manifest_sha256,root,original_source_bytes):
    """Compact plan, using authenticated registry order (not mtime discovery).

    Missing data is strictly a prior verified oldest prefix. Offset is only
    original scalar A; never re-cap hypothetical archived random data.
    """
    m,present,excluded=_validated(manifest_bytes,expected_manifest_sha256,root)
    source=_original(original_source_bytes,m["seed"])
    total=sum(r["rows"] for r in present)
    ex=sum(r["rows"] for r in present if r["id"] in excluded)
    available=total-ex
    counted=(min(sum(r["rows"] for r in present if r["random"]),m["min_rows"])
             +sum(r["rows"] for r in present if not r["random"]))
    _require(available>=m["min_rows"],"eligible row minimum")
    desired=source["compute_desired_num_rows"](counted,m["min_rows"],m["offset"],
                 m["exponent"],m["expand"],m["scale"],m["max_rows"])
    end=total+m["offset"];max_end=end;lo=end;used=0;selected=[]
    for r in reversed(present):
        n=r["rows"];start=end-n
        _require([start,end]==[r["start"],r["end"]],"interval mismatch")
        if r["id"] not in excluded:
            selected.append([r["id"],n,[start,end]])
            lo=min(lo,start);used+=n
            if used>=desired:break
        end=start
    return {"schema":"katatank-row-plan-v1","manifest_sha256":expected_manifest_sha256,
            "source_sha256":digest(original_source_bytes),"offset":m["offset"],
            "seed":m["seed"],"keep_rows":m["keep_rows"],"total":total,
            "excluded":ex,"available":available,"counted":counted,"desired":desired,
            "used":used,"range":[lo,max_end],"selected":selected}

def _preview_verified_plan(plan,original_source_bytes):
    """Private materializer. Only call with a recomputed plan; bound its true
    selected reference count even if this private contract is accidentally
    violated. No allocation occurs before validation of all selected shards.
    """
    _require(plan["source_sha256"]==digest(original_source_bytes),"original shuffle source fingerprint")
    total=0
    ids=set()
    _require(type(plan["selected"]) is list and bool(plan["selected"]),
             "invalid selected reference count")
    for row in plan["selected"]:
        _require(type(row) is list and len(row)==3,"invalid selected reference count")
        sid,n,interval=row
        _require(type(sid) is str and bool(sid) and sid not in ids and _positive_int(n) and
                 type(interval) is list and len(interval)==2 and
                 all(type(x) is int and x>=0 for x in interval) and interval[1]-interval[0]==n,
                 "invalid selected reference count")
        ids.add(sid)
        total+=n
    _require(_positive_int(plan["used"]) and total==plan["used"],"selected row count mismatch")
    _require(total<=MAX_PREVIEW_ROWS,"bounded reference preview limit")
    source=_original(original_source_bytes,plan["seed"])
    refs=[[sid,i] for sid,n,_ in plan["selected"] for i in range(n)]
    keep=min(len(refs),plan["keep_rows"]) if plan["keep_rows"] is not None else len(refs)
    indices=source["joint_shuffle_take_first_n"](keep,[np.arange(len(refs),dtype=np.int64)])[0]
    return {"schema":"katatank-row-reference-preview-v1","plan_sha256":digest(canonical(plan)),
            "manifest_sha256":plan["manifest_sha256"],"seed":plan["seed"],
            "refs":[refs[int(i)] for i in indices]}

def preview_refs(manifest_bytes,expected_manifest_sha256=None,root=None,original_source_bytes=None,
                 claimed_plan=None):
    """Authenticated public bounded preview; never accept an unverified plan
    directly. Fixed seed reference preview, not original CLI RNG stream.
    """
    _require(type(manifest_bytes) is bytes and expected_manifest_sha256 is not None and
             root is not None and type(original_source_bytes) is bytes,
             "preview requires manifest and trusted digest")
    plan=plan_rows(manifest_bytes,expected_manifest_sha256,root,original_source_bytes)
    if claimed_plan is not None:
        _require(canonical(plan)==canonical(claimed_plan),"plan mismatch")
    return _preview_verified_plan(plan,original_source_bytes)

def verify_plan_and_preview(manifest_bytes,expected_manifest_sha256,root,original_source_bytes,
                            claimed_plan,claimed_preview):
    """Recompute plan and preview; no trust in caller-supplied counts or refs."""
    actual=plan_rows(manifest_bytes,expected_manifest_sha256,root,original_source_bytes)
    _require(canonical(actual)==canonical(claimed_plan),"plan mismatch")
    prev=_preview_verified_plan(actual,original_source_bytes)
    _require(canonical(prev)==canonical(claimed_preview),"preview reference mismatch")
    return actual,prev
