"""Independent public kernel capability proof. No strategy or private data."""
import errno,json,os,hashlib,sys,socket
from pathlib import Path
def need(c,m):
    if not c:raise RuntimeError(m)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    need(sys.version_info[:3]==(3,12,16) and sys.version_info.releaselevel=="final","fixed runtime")
    need(sys.executable=="/runtime/bin/python3.12","fixed executable path")
    need(sha(sys.executable)=="a9daa2903823e8bc0ce562bcf07be5a9ae27cf5d9d6dccf492438f0a310c0982","python binary")
    need(sha("/runtime/lib/libpython3.12.so.1.0")=="b3e907bf0aab560bf49d5f15d24f7e262e74c048143fd5e1d4d95ef80619ac1c","libpython binary")
    ro={p:bool(os.statvfs(p).f_flag&os.ST_RDONLY) for p in ("/","/input","/input/repo","/control","/runtime","/out")}
    need(all(ro[p] for p in ro if p!="/out") and not ro["/out"],"mount proof")
    need(not Path("/workspace").exists() and not Path("/home/runner/work").exists(),"host work tree exposed")
    status=dict((x.split(":",1)[0],x.split(":",1)[1].strip()) for x in Path("/proc/self/status").read_text().splitlines() if ":" in x)
    need(status["CapEff"]=="0"*16 and status["NoNewPrivs"]=="1","capability proof")
    route=Path("/proc/net/route").read_text().splitlines()
    expected=["Iface","Destination","Gateway","Flags","RefCnt","Use","Metric","Mask","MTU","Window","IRTT"]
    need(len(route)==0 or len(route)==1 and route[0].split()==expected,"route proof")
    with socket.socket() as sock:
        sock.settimeout(1);net=sock.connect_ex(("192.0.2.1",9))
    need(net==errno.ENETUNREACH,"network proof")
    p=Path("/input/isolation-sentinel.txt");before=sha(p);errors={}
    for key,path in (("input",p),("root",Path("/tmp/r211-forbidden"))):
        try:path.write_bytes(b"never write")
        except OSError as e:errors[key]=e.errno
        else:raise RuntimeError("write was not blocked: "+key)
    need(errors=={"input":errno.EROFS,"root":errno.EROFS} and sha(p)==before,"real readonly rejection")
    out=Path("/out/probe-marker");out.write_bytes(b"public isolated output")
    need(out.read_bytes()==b"public isolated output","actual output writable")
    result={"status":"PASS","scope":"actual independent CI kernel isolation public sentinel only",
            "mount_readonly":ro,"cap_eff":status["CapEff"],"no_new_privs":status["NoNewPrivs"],
            "namespaces":{x:os.readlink("/proc/self/ns/"+x) for x in ("user","net","mnt","pid")},
            "route":route,"connect_errno":net,"write_errno":errors,"input_before_after_sha":before,
            "python":sys.version,"python_sha":sha(sys.executable),"libpython_sha":sha("/runtime/lib/libpython3.12.so.1.0"),
            "uid_map":Path("/proc/self/uid_map").read_text(),"gid_map":Path("/proc/self/gid_map").read_text(),"target":json.loads(Path("/input/target.json").read_text())}
    Path("/out/isolation-result.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__":
    try:main()
    except Exception as e:
        print("R211_ISOLATION_HARD_FAIL",type(e).__name__,str(e),file=sys.stderr);sys.exit(1)
