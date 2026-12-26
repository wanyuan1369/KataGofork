"""Fail-closed three-way Git audit; only explicit path/status entries allowed."""
import json
import subprocess
import sys
from pathlib import Path

BASE = "7c2d949c89872bcb040e8ee1189cd3193ee4a3bb"
TREE = "9c56d5aea46a5d1721f45141cec5fd6f3102033b"
ROOT = Path(__file__).resolve().parent.parent

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])

def changes(a,b):
    fields = git("diff", "--no-renames", "--name-status", "-z", a,b).split(b"\0")
    if fields[-1] != b"": raise RuntimeError("invalid diff")
    fields.pop()
    if len(fields)%2: raise RuntimeError("invalid diff")
    return {p.decode("utf8"):s.decode("ascii") for s,p in zip(fields[::2],fields[1::2])}

def main():
    official, fork, port = sys.argv[1:4]
    assert git("rev-parse", BASE+"^{tree}").decode().strip() == TREE
    assert git("rev-parse", fork+"^{tree}").decode().strip() == TREE, "fork baseline drift"
    assert git("merge-base", BASE,port).decode().strip() == BASE, "port ancestry changed"
    manifest=json.loads((ROOT/"katatank/manifest.json").read_text())
    expected={p:v["status"] for p,v in manifest.items()}
    delta=changes(BASE,port)
    upstream=changes(BASE,official)
    overlap=sorted(set(delta)&set(upstream))
    report={"base":BASE,"official":git("rev-parse",official).decode().strip(),
            "fork":git("rev-parse",fork).decode().strip(),
            "port":git("rev-parse",port).decode().strip(),
            "port_delta":delta,"upstream_delta":upstream,"overlap":overlap,
            "unregistered":{p:s for p,s in delta.items() if expected.get(p)!=s},
            "missing":{p:s for p,s in expected.items() if delta.get(p)!=s}}
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return int(bool(report["unregistered"] or report["missing"] or overlap))
if __name__=="__main__": sys.exit(main())
