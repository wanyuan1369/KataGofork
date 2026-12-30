"""Trusted host packaging only. Actual child evidence, no symlink following."""
import hashlib,json,os,stat,sys,zipfile
from pathlib import Path
def main():
    work=Path(sys.argv[1])
    if work.resolve()!=work or not work.is_dir():raise SystemExit("missing evidence root")
    out=work/"actual-evidence.zip"
    if out.exists():raise SystemExit("immutable evidence archive")
    files={};links={};dirs=[]
    def visit(p):
        rel=p.relative_to(work).as_posix()
        st=p.lstat()
        if stat.S_ISLNK(st.st_mode):
            links[rel]={"target":os.readlink(p),"mtime_ns":st.st_mtime_ns};return
        if stat.S_ISDIR(st.st_mode):
            dirs.append(rel)
            for f in sorted(p.iterdir()):visit(f)
            return
        if stat.S_ISREG(st.st_mode):
            with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW),"rb") as f:
                raw=f.read()
            files[rel]=(raw,st.st_mtime_ns)
            return
        raise RuntimeError("unexpected evidence node "+rel)
    for d in ("evidence","out"):
        p=work/d
        if p.is_dir() and not p.is_symlink():visit(p)
    if not files:raise SystemExit("no actual evidence files")
    meta={"format":"public synthetic fixture and actual CI logs, symlinks not followed; mtimes separate",
          "files":{k:{"sha256":hashlib.sha256(v[0]).hexdigest(),"bytes":len(v[0]),"mtime_ns":v[1]} for k,v in files.items()},
          "symlinks":links,"directories":dirs}
    with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for p,(b,_) in sorted(files.items()):z.writestr(p,b)
        z.writestr("evidence-manifest.json",json.dumps(meta,sort_keys=True,indent=2)+"\n")
    print("R211 archive",out,hashlib.sha256(out.read_bytes()).hexdigest(),len(files),"regular files")
if __name__=="__main__":main()
