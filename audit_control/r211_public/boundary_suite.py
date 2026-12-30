"""Independent R211 public-only boundary checks. No private R210 inputs."""
import ast
import errno
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import runpy
import socket
import stat
import subprocess
import sys
import sysconfig
import tarfile

RUNNER_SHA = "de3f7e4ef7587a1e2a417f61c35b6e2a6f6b63a445bb147cc72cba2e043f514a"
REG_SHA = "219c8e21f99be0d8c0b75de72a91fd172e052010c5389ae6ee25638b300856c4"
BIND_SHA = "bf7379ca114b8012d276e5c53503ed4f8e65ed545d38d88c79d94e75305c098e"
OFFICIAL = "16c74994afef323d2de715f671547410fe948504"
FORK = "7c2d949c89872bcb040e8ee1189cd3193ee4a3bb"
OFFICIAL_SHA = "651ea7499001aea35d1c2c7a101d61520d7d8a9b2b890f17d934f4e23133725d"
FORK_SHA = "e8dc0c8ae84ebd595066c5befe11cf366cfaddfb993cc843bc2400681f2fbb2b"


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest_file(path, expected):
    raw = Path(path).read_bytes()
    need(sha(raw) == expected, "input fingerprint mismatch: " + str(path))
    return raw


def emit(prefix, obj):
    print(prefix + " " + json.dumps(obj, sort_keys=True), file=sys.stderr, flush=True)


def isolation(inp, out):
    # The independent host launcher must also attest real namespace creation
    # and mount setup. This per-child check cannot substitute for host proof.
    need(sys.executable == "/runtime/bin/python3.12" and sys.version_info[:3] == (3, 12, 16)
         and sys.version_info.releaselevel == "final", "fixed Python executable/version mismatch")
    need(os.environ.get("PYTHONHOME") == "/runtime" and os.environ.get("LD_LIBRARY_PATH") == "/runtime/lib",
         "fixed runtime library/prefix environment mismatch")
    status = Path("/proc/self/status").read_text()
    cap = re.search(r"^CapEff:\s+([0-9a-f]+)$", status, re.M)
    nnp = re.search(r"^NoNewPrivs:\s+(\d+)$", status, re.M)
    ro = {str(p): bool(os.statvfs(p).f_flag & os.ST_RDONLY)
          for p in (Path("/"), inp, inp / "repo", Path("/control"), Path("/runtime"), out)}
    need(all(ro[p] for p in ("/", str(inp), str(inp / "repo"), "/control", "/runtime")) and not ro[str(out)],
         "actual root/input/control read-only or output writable gate")
    need(cap is not None and int(cap[1], 16) == 0 and nnp is not None and nnp[1] == "1",
         "actual capability or no-new-privileges gate")
    need(not Path("/workspace").exists(), "host workspace exposed")
    route = Path("/proc/net/route").read_text()
    route_rows = route.splitlines()
    header = "Iface Destination Gateway Flags RefCnt Use Metric Mask MTU Window IRTT".split()
    need(not route_rows or (len(route_rows) == 1 and route_rows[0].split() == header), "network routes present or unexpected table")
    with socket.socket() as sock:
        sock.settimeout(1)
        en = sock.connect_ex(("192.0.2.1", 9))
    need(en == errno.ENETUNREACH, "network not demonstrably unreachable")
    return {"readonly": ro, "cap_eff": cap[1], "no_new_privs": nnp[1],
            "route": route, "connect_errno": en, "optimize": sys.flags.optimize,
            "python_executable": sys.executable, "python_version": sys.version,
            "pythonhome": os.environ["PYTHONHOME"], "ld_library_path": os.environ["LD_LIBRARY_PATH"],
            "namespaces": {k: os.readlink("/proc/self/ns/" + k) for k in ("user", "net", "mnt", "pid")}}


def load_module(path):
    spec = importlib.util.spec_from_file_location("_r211_exact_boundary_runner", path)
    need(spec is not None and spec.loader is not None, "runner module load specification")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_tar(entries):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as t:
        for name, data in entries:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mtime = 1
            t.addfile(ti, io.BytesIO(data))
    return out.getvalue()


def run_id(case):
    return "r210-" + sha(case.encode())[:20]


def case_args(case, inp, out, case_dir):
    root = inp
    reg = root / "r209-registration/registration.json"
    hard = root / "r209_1-registration/registration.json"
    args = [str(reg), str(root), str(hard), str(case_dir), run_id(case)]
    if case.startswith("T04_"):
        args.pop()
    elif case.startswith("T05_"):
        args.append("extra")
    elif case.startswith("T06_"):
        args[-1] = "--unapproved"
    elif case.startswith("T07_"):
        args[-1] = "../bad"
    elif case == "T08a_OUT_EQUAL_EVIDENCE_ROOT":
        args[3] = str(inp)
    elif case == "T08b_OUT_ANCESTOR_EVIDENCE_ROOT":
        args[3] = "/"
    elif case == "T08c_OUT_DESCENDANT_REPO":
        args[3] = str(inp / "repo")
    elif case.startswith("T09_"):
        args[3] = "/out_alias"
    elif case.startswith(("T13_", "T14_", "T27a_")):
        name = case.split("_", 1)[0].lower()
        root = inp / "r211-boundary" / name
        args[:3] = [str(root / "r209-registration/registration.json"), str(root),
                    str(root / "r209_1-registration/registration.json")]
    elif case.startswith("T27b_"):
        args[1] = "/input_alias"
    return args


def primitive(case, module, inp, case_dir):
    allowed = {(op, ref + ":python/shuffle.py") for op in ("show", "rev-parse") for ref in (OFFICIAL, FORK)}
    forbidden = {
        "T25a_CONFIG": ("config", "--list"),
        "T25b_FETCH": ("fetch", "origin"),
        "T25c_CHECKOUT": ("checkout", "HEAD"),
        "T25d_UPDATE_REF": ("update-ref", "refs/heads/test", "HEAD"),
        "T26a_UNKNOWN_REF": ("show", "0" * 40 + ":python/shuffle.py"),
        "T26b_UNKNOWN_PATH": ("show", OFFICIAL + ":unregistered.py"),
        "T26c_OPTION_LIKE_DATUM": ("show", "--output=/out/unregistered"),
    }
    if case == "T24_ORIGINAL_SOURCE_FINGERPRINT":
        raw = digest_file(inp / "official-shuffle.py", OFFICIAL_SHA)
        module._check_source(raw + b"\n", OFFICIAL_SHA)
    elif case in forbidden:
        module._read_git(inp / "repo", forbidden[case], allowed)
    elif case.startswith("T28"):
        entries = {
            "T28a_MISSING_MEMBER": [],
            "T28b_DUPLICATE_MEMBER": [("./fixture", b"same"), ("./fixture", b"same")],
            "T28c_MEMBER_HASH_MISMATCH": [("./fixture", b"changed")],
        }[case]
        module._members(synthetic_tar(entries), {"./fixture": sha(b"same")})
    elif case.startswith("T29"):
        root = case_dir / "test_root"
        outside = case_dir / "outside-sentinel"
        dest = {
            "T29a_TRAVERSAL": root / "../outside-sentinel",
            "T29b_ABSOLUTE": outside,
            "T29c_SYMLINK_DESTINATION": root / "alias",
        }[case]
        module._write_checked(root, dest, b"must not write")
    else:
        raise RuntimeError("unknown targeted primitive")


def child(case, inp, out, case_dir):
    proof = isolation(inp, out)
    emit("R211_CHILD_ISOLATION", proof)
    runner = inp / "safe_runner.py"
    digest_file(runner, RUNNER_SHA)
    # Preload standard libraries used by exact runner before measuring effects.
    import contextlib, copy, math, time, types, typing, zipfile
    stdlib = Path(sysconfig.get_path("stdlib")).resolve()
    need(stdlib == Path("/runtime/lib/python3.12"), "fixed stdlib prefix mismatch")
    before_modules = set(sys.modules)
    events = {"reads": [], "writes": [], "process": [], "network": [], "imports": []}

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
            path = os.fsdecode(args[0])
            flags = args[2] if len(args) > 2 else 0
            if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                events["writes"].append({"event": event, "path": path})
            elif path.startswith(("/input", "/out", "/control", "/workspace")):
                events["reads"].append(path)
        elif event in ("os.mkdir", "os.remove", "os.rename", "os.symlink", "os.rmdir", "os.link", "os.chmod", "os.utime"):
            events["writes"].append({"event": event, "args": str(args)})
        elif event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork"):
            events["process"].append({"event": event, "args": str(args)})
        elif event in ("socket.connect", "socket.bind", "socket.getaddrinfo"):
            events["network"].append({"event": event, "address": list(args[1]) if event == "socket.connect" and len(args) == 2 and isinstance(args[1], tuple) else None})
        elif event == "import" and args and isinstance(args[0], str):
            events["imports"].append(args[0])

    sys.addaudithook(hook)
    mode = "import" if case.startswith("P210_IMPORT") else "primitive" if case.startswith(("T24_", "T25", "T26", "T28", "T29")) else "runner"
    code = 99
    try:
        if mode == "import":
            sys.argv = ["bogus-import", "--unapproved", "/input", "/out"]
            module = load_module(runner)
            need(callable(getattr(module, "main", None)), "missing main")
            code = 0
        elif mode == "primitive":
            module = load_module(runner)
            try:
                primitive(case, module, inp, case_dir)
            except module.EntryError as ex:
                print("R211_PRIMITIVE_REJECT " + str(ex), flush=True)
                code = 0
            else:
                code = 1
        else:
            sys.argv = [str(runner), *case_args(case, inp, out, case_dir)]
            try:
                runpy.run_path(str(runner), run_name="__main__")
            except SystemExit as ex:
                code = ex.code if type(ex.code) is int else 98
            else:
                code = 0
    finally:
        new = sorted(set(sys.modules) - before_modules)
        nonstdlib = []
        for name in new:
            m = sys.modules.get(name)
            spec = getattr(m, "__spec__", None)
            origin = getattr(spec, "origin", None)
            if origin in ("built-in", "frozen"):
                continue
            if not isinstance(origin, str):
                nonstdlib.append({"module": name, "origin": origin})
                continue
            q = Path(origin).resolve()
            if not q.is_relative_to(stdlib) or any(x in ("site-packages", "dist-packages") for x in q.parts):
                nonstdlib.append({"module": name, "origin": origin})
        emit("R211_CHILD_AUDIT", {"mode": mode, "events": events,
              "new_forbidden_modules": [x for x in new if x.startswith("numpy") or "manifest_row_plan" in x],
              "new_nonstdlib_modules": nonstdlib, "stdlib": str(stdlib), "exit": code})
    return code


def state(p):
    if p.is_symlink():
        return {"symlink": os.readlink(p), "mtime_ns": p.lstat().st_mtime_ns}
    if not p.exists():
        return {"absent": True}
    st = p.stat()
    if p.is_file():
        return {"sha256": sha(p.read_bytes()), "mtime_ns": st.st_mtime_ns, "mode": stat.S_IMODE(st.st_mode)}
    need(p.is_dir(), "unexpected output fixture kind")
    # Include parent-directory mtime so create/unlink cannot silently pass.
    return {"directory": True, "mtime_ns": st.st_mtime_ns,
            "files": {q.name: state(q) for q in sorted(p.iterdir())}}


def prepare(case, case_dir):
    case_dir.mkdir(mode=0o700, exist_ok=False)
    target = case_dir / run_id(case)
    if case.startswith(("T10_", "T11_")):
        target.mkdir()
        if case.startswith("T11_"):
            (target / "sentinel").write_bytes(b"public existing sentinel")
    elif case.startswith("T12_"):
        alt = case_dir / "symlink-target"
        alt.mkdir()
        (alt / "sentinel").write_bytes(b"public symlink sentinel")
        target.symlink_to(alt)
    elif case.startswith("T29"):
        outside = case_dir / "outside-sentinel"
        outside.write_bytes(b"public outside sentinel")
        root = case_dir / "test_root"
        root.mkdir()
        (root / "alias").symlink_to(outside)


def expected(case):
    if case.startswith("P210_IMPORT"):
        return 0, None
    table = {
        "T01": "optimized interpreter not permitted", "T02": "optimized interpreter not permitted",
        "T03": "optimized interpreter not permitted", "T04": "invalid argv contract",
        "T05": "invalid argv contract", "T06": "invalid argv contract",
        "T07": "invalid run id", "T08": "output root overlap", "T09": "noncanonical output root path",
        "T10": "output run already exists", "T11": "output run already exists", "T12": "output run already exists",
        "T13": "missing registry", "T14": "registry fingerprint mismatch",
        "T24": "original source fingerprint mismatch", "T25": "Git query not whitelisted",
        "T26": "Git query not whitelisted", "T29": "output path escape",
    }
    name = case[:3]
    if name == "T27":
        return 2, "noncanonical registry path" if case.startswith("T27a") else "noncanonical evidence root path"
    if name == "T28":
        return 0, {"T28a_MISSING_MEMBER": "missing archive member", "T28b_DUPLICATE_MEMBER": "duplicate archive member",
                   "T28c_MEMBER_HASH_MISMATCH": "archive member fingerprint mismatch"}[case]
    return (0 if name in ("T24", "T25", "T26", "T29") else 2), table[name]


def parent(inp, out):
    need(inp == Path("/input") and out == Path("/out"), "fixed public jail roots")
    proof = isolation(inp, out)
    raw = digest_file(inp / "registration-public.json", REG_SHA)
    bindings = json.loads(digest_file(inp / "bindings-public.json", BIND_SHA))
    reg = json.loads(raw)
    need(bindings["registration_sha256"] == REG_SHA, "binding registration mismatch")
    need(not any(reg["authorization"].values()), "registration must not self-authorize")
    digest_file(inp / "safe_runner.py", RUNNER_SHA)
    digest_file(inp / "manifest_row_plan.py", reg["existing_public_candidate"]["source"]["sha256"])
    digest_file(inp / "official-shuffle.py", OFFICIAL_SHA)
    digest_file(inp / "fork-shuffle.py", FORK_SHA)
    pos = [x["id"] for x in reg["new_runner_boundary_subset"]["positive"]]
    neg = [x["id"] for x in reg["new_runner_boundary_subset"]["negative"]]
    need(neg == [x["id"] for x in bindings["runner_public_boundary_cases"]] and len(pos) == 2 and len(neg) == 32
         and len(set(pos + neg)) == 34, "exact public gate denominator")
    # Real read-only variants required: do not substitute a mocked path guard.
    variants = inp / "r211-boundary"
    need((inp / "repo").is_dir() and Path("/input_alias").is_symlink() and Path("/input_alias").resolve() == inp
         and Path("/out_alias").is_symlink() and Path("/out_alias").resolve() == out, "missing public alias fixture")
    need((variants / "t13/r209-registration").is_dir() and
         not os.path.lexists(variants / "t13/r209-registration/registration.json"), "invalid T13 absent registry")
    need((variants / "t14/r209-registration/registration.json").read_bytes() == b"{}", "invalid public dummy registry")
    alias = variants / "t27a/r209-registration/registration.json"
    need(alias.is_symlink() and alias.resolve() == Path("/control/public-dummy-registry.json") and
         not alias.resolve().is_relative_to(inp) and alias.read_bytes() == b"{}",
         "invalid T27a actual symlink fixture")
    suite = out / "boundary-suite"
    need(not os.path.lexists(out / "boundary-result.json"), "immutable boundary result")
    suite.mkdir(exist_ok=False)
    rows = []
    for case in pos + neg:
        d = suite / case
        prepare(case, d)
        pre = state(d)
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C", "PYTHONHASHSEED": "0",
               "PYTHONHOME": "/runtime", "LD_LIBRARY_PATH": "/runtime/lib",
               "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        flags = ["-O"] if case in ("P210_IMPORT_OPTIMIZED_INERT", "T01_PYTHON_O") else ["-OO"] if case == "T02_PYTHON_OO" else []
        if case == "T03_ENV_PYTHONOPTIMIZE":
            env["PYTHONOPTIMIZE"] = "1"
        cmd = [sys.executable, *flags, "-B", str(Path(__file__).resolve()), "--child", str(inp), str(out), case, str(d)]
        try:
            p = subprocess.run(cmd, env=env, cwd="/", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               timeout=40, check=False)
        except subprocess.TimeoutExpired as exc:
            p = subprocess.CompletedProcess(cmd, 124, exc.stdout or b"", (exc.stderr or b"") + b"\nR211_TIMEOUT\n")
        post = state(d)
        # Raw child logs kept after checking that the child fixture was not mutated.
        (d / "stdout").write_bytes(p.stdout)
        (d / "stderr").write_bytes(p.stderr)
        stderr = p.stderr.decode("utf-8", errors="replace").splitlines()
        stdout = p.stdout.decode("utf-8", errors="replace").splitlines()
        iso = [json.loads(x.split(" ", 1)[1]) for x in stderr if x.startswith("R211_CHILD_ISOLATION ")]
        aud = [json.loads(x.split(" ", 1)[1]) for x in stderr if x.startswith("R211_CHILD_AUDIT ")]
        code, reason = expected(case)
        reject = [x[len("R210_REJECT "):] for x in stderr if x.startswith("R210_REJECT ")]
        prim = [x[len("R211_PRIMITIVE_REJECT "):] for x in stdout if x.startswith("R211_PRIMITIVE_REJECT ")]
        good = (len(iso) == len(aud) == 1 and p.returncode == code and pre == post
                and not any(x.startswith("R210_GIT_READ ") for x in stderr))
        if good:
            z, a = iso[0], aud[0]
            opt = 2 if case == "T02_PYTHON_OO" else 1 if flags or case == "T03_ENV_PYTHONOPTIMIZE" else 0
            ev = a["events"]
            # These three actual entry negatives reach the exact runner's
            # own test-net ENETUNREACH check before rejecting the registry.
            # This is not an external network action; deny any other attempt.
            expected_net = [{"event": "socket.connect", "address": ["192.0.2.1", 9]}] if case.startswith(("T13_", "T14_", "T27a_")) else []
            good = (z["namespaces"] == proof["namespaces"] and z["readonly"] == proof["readonly"]
                    and z["optimize"] == opt and a["exit"] == p.returncode and not ev["writes"]
                    and not ev["process"] and ev["network"] == expected_net and not a["new_forbidden_modules"]
                    and not a["new_nonstdlib_modules"]
                    and not any(x.startswith("numpy") or "manifest_row_plan" in x for x in ev["imports"]))
            # Every child may read only the frozen runner source and its own
            # harness loading. Stdlib/runtime reads outside these audited
            # roots are permitted. No private or unrelated data access.
            permitted_reads = {"/input/safe_runner.py", "/control/boundary_suite.py"}
            if case.startswith(("T13_", "T14_", "T27a_")):
                variant = case.split("_", 1)[0].lower()
                permitted_reads.add("/input/r211-boundary/" + variant + "/r209-registration/registration.json")
            elif case == "T24_ORIGINAL_SOURCE_FINGERPRINT":
                permitted_reads.add("/input/official-shuffle.py")
            # No pycache writes; CPython may test a read-only cached path
            # while loading source. Only the exact runner cache filename
            # for the observed optimization mode is eligible, never any
            # other data path or site-package import.
            cache = importlib.util.cache_from_source("/input/safe_runner.py", optimization=str(opt) if opt else "")
            permitted_reads.add(cache)
            good = good and all(s in permitted_reads for s in ev["reads"])
            if reason is None:
                good = good and not reject and not prim
            else:
                observed = prim if code == 0 else reject
                good = good and observed == [reason]
        rows.append({"case": case, "argv": cmd, "exit": p.returncode, "expected_exit": code, "expected_reason": reason,
                     "observed_reject": reject, "observed_primitive_reject": prim,
                     "isolation": iso, "audit": aud, "before": pre, "after": post, "pass": good,
                     "stdout_sha256": sha(p.stdout), "stderr_sha256": sha(p.stderr)})
        print(case, "PASS" if good else "FAIL", flush=True)
    passed = sum(x["pass"] for x in rows)
    report = {"schema": "r211-public-runner-boundary-v1", "registration_sha256": REG_SHA,
              "bindings_sha256": BIND_SHA, "runner_sha256": RUNNER_SHA, "parent_isolation": proof,
              "positive_total": 2, "negative_total": 32, "passed": passed, "total": len(rows),
              "status": "PASS" if passed == len(rows) == 34 else "FAIL", "cases": rows,
              "private_suite_executed": False, "explicit_not_executed": reg["new_runner_boundary_subset"]["explicit_not_executed_here"],
              "boundary": "Primitive exit 0 is observed refusal, direct runner negative 2. Parent host isolation receipt also required."}
    (out / "boundary-result.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return 0 if passed == len(rows) == 34 else 1


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--child":
        sys.exit(child(sys.argv[4], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[5])))
    need(len(sys.argv) == 3, "usage: boundary_suite.py /input /out")
    sys.exit(parent(Path(sys.argv[1]), Path(sys.argv[2])))
