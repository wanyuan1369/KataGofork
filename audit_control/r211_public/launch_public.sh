#!/bin/bash
# Exact unprivileged-host-user namespace isolation; no privileged fallback.
set -euo pipefail
MODE="${1:?probe/module/boundary}"; [[ "$MODE" == probe || "$MODE" == module || "$MODE" == boundary ]] || exit 90
WORK="${R211_WORK:?}"; D="$(cd -- "$(dirname -- "$0")" && pwd -P)"
EXPECTED="${RUNNER_TEMP:?}/r211-${GITHUB_RUN_ID:?}-${GITHUB_JOB:?}-${GITHUB_RUN_ATTEMPT:?}"
test "$WORK" = "$EXPECTED"; test "$(realpath "$WORK")" = "$WORK"
mkdir -p "$WORK/evidence"
exec > >(tee "$WORK/evidence/$MODE-launch.log") 2>&1
command -v unshare chroot mount setpriv findmnt >/dev/null
J="$WORK/jail-$MODE"; test ! -e "$J"
mkdir -p "$J/usr" "$J/runtime" "$J/proc" "$J/dev" "$J/input" "$J/control" "$J/out" "$J/tmp" "$J/etc"
for p in bin sbin lib lib64; do
 if test -L "/$p"; then ln -s "$(readlink "/$p")" "$J/$p"; else mkdir -p "$J/$p";fi
done
for p in null urandom random zero; do touch "$J/dev/$p"; done
ln -s /input "$J/input_alias"; ln -s /out "$J/out_alias"
printf 'public isolated sentinel\n' > "$WORK/input/isolation-sentinel.txt"
cp "$WORK/evidence/target.json" "$WORK/input/target.json"
UIDNUM="$(id -u)"; GIDNUM="$(id -g)"; test "$UIDNUM" -ne 0
HOST_USER="$(readlink /proc/self/ns/user)"; HOST_NET="$(readlink /proc/self/ns/net)"
HOST_MNT="$(readlink /proc/self/ns/mnt)"; HOST_PID="$(readlink /proc/self/ns/pid)"
printf '{"user":"%s","net":"%s","mnt":"%s","pid":"%s","uid":%s,"gid":%s}\n' "$HOST_USER" "$HOST_NET" "$HOST_MNT" "$HOST_PID" "$UIDNUM" "$GIDNUM" > "$WORK/input/host-isolation.json"
cp "$WORK/input/host-isolation.json" "$WORK/evidence/$MODE-host-isolation.json"
(cd "$WORK/input" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/evidence/$MODE-input-before.sha256"
(cd "$WORK/control" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/evidence/$MODE-control-before.sha256"
find "$WORK/input" -type l -printf '%P -> %l\n' | LC_ALL=C sort > "$WORK/evidence/$MODE-symlinks-before"
# Strict same isolation as real R210: host ordinary uid mapped to namespace uid0.
# If hosted permission forbids userns/mount/pid/network, fail and do not weaken.
set +e
unshare --user --map-root-user --net --mount --pid --fork --kill-child=SIGKILL --propagation private /bin/bash -ec '
  W="$1"; J="$2"; mode="$3"; uid="$4"; gid="$5"
  test "$(id -u)" = 0
  read -r a b c < /proc/self/uid_map; test "$a" = 0 && test "$b" = "$uid" && test "$c" = 1
  read -r a b c < /proc/self/gid_map; test "$a" = 0 && test "$b" = "$gid" && test "$c" = 1
  printf "R211_UID_MAP "; cat /proc/self/uid_map
  printf "R211_GID_MAP "; cat /proc/self/gid_map
  for ns in user net mnt pid; do printf "R211_CHILD_NS %s %s\n" "$ns" "$(readlink /proc/self/ns/$ns)"; done
  mount --bind "$J" "$J"
  mount --bind /usr "$J/usr"; mount -o remount,bind,ro "$J/usr"
  for p in bin sbin lib lib64; do if test ! -L "/$p" && test -d "/$p"; then mount --bind "/$p" "$J/$p"; mount -o remount,bind,ro "$J/$p"; fi; done
  for p in null urandom random zero; do mount --bind "/dev/$p" "$J/dev/$p"; done
  mount -t proc -o ro,nosuid,nodev,noexec proc "$J/proc"
  for p in runtime input control; do mount --bind "$W/$p" "$J/$p"; mount -o remount,bind,ro "$J/$p"; done
  mount --bind "$W/out" "$J/out"
  mount -o remount,bind,ro "$J"
  for p in "$J" "$J/input" "$J/control" "$J/runtime" "$J/out"; do printf "R211_MOUNT ";findmnt -no TARGET,OPTIONS "$p";done
  if [[ "$mode" == probe ]]; then script=/control/isolation_probe.py; args=()
  elif [[ "$mode" == module ]]; then script=/control/module_suite.py; args=(/input /out)
  elif [[ "$mode" == boundary ]]; then script=/control/boundary_suite.py; args=(/input /out)
  else exit 90; fi
  exec chroot "$J" /usr/bin/setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/tmp LANG=C PYTHONHOME=/runtime LD_LIBRARY_PATH=/runtime/lib PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /runtime/bin/python3.12 -B "$script" "${args[@]}"
' bash "$WORK" "$J" "$MODE" "$UIDNUM" "$GIDNUM"
rc=$?
set -e
printf '%s\n' "$rc" > "$WORK/evidence/$MODE-actual-exit"
(cd "$WORK/input" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/evidence/$MODE-input-after.sha256"
(cd "$WORK/control" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/evidence/$MODE-control-after.sha256"
find "$WORK/input" -type l -printf '%P -> %l\n' | LC_ALL=C sort > "$WORK/evidence/$MODE-symlinks-after"
cmp "$WORK/evidence/$MODE-input-before.sha256" "$WORK/evidence/$MODE-input-after.sha256"
cmp "$WORK/evidence/$MODE-control-before.sha256" "$WORK/evidence/$MODE-control-after.sha256"
cmp "$WORK/evidence/$MODE-symlinks-before" "$WORK/evidence/$MODE-symlinks-after"
test "$rc" = 0 || { echo "R211_ISOLATION_OR_TEST_RED exit=$rc; exact user namespace required, no fallback"; exit "$rc"; }
if [[ "$MODE" == probe ]]; then report=isolation-result.json
elif [[ "$MODE" == module ]]; then report=module-result.json
else report=boundary-result.json;fi
test -f "$WORK/out/$report"
# Trusted reporting only; actual test proof and source binding inside job.
PYTHONHOME="$WORK/runtime" LD_LIBRARY_PATH="$WORK/runtime/lib" PYTHONDONTWRITEBYTECODE=1 "$WORK/runtime/bin/python3.12" -B - "$MODE" "$WORK/out/$report" "$WORK/evidence" <<'PY'
import json,sys,hashlib
from pathlib import Path
m=sys.argv[1];rp=Path(sys.argv[2]);e=Path(sys.argv[3]);q=json.loads(rp.read_bytes());target=json.loads((e/"target.json").read_bytes())
host=json.loads((e/(m+"-host-isolation.json")).read_bytes())
def need(c):
    if not c:raise SystemExit("R211 actual result admission mismatch")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
need(q["status"]=="PASS")
if m=="module":
    need(q["test_total"]==q["test_passed"]==73 and q["reference_rows"]==580)
    proof=q["isolation_proof"];need(int(proof["CapEff"],16)==0 and proof["NoNewPrivs"]=="1" and proof["test_net_connect_ex"]==101)
    ro=proof["readonly"];ns=proof["namespaces"]
elif m=="boundary":
    need(q["total"]==q["passed"]==34 and not q["private_suite_executed"])
    proof=q["parent_isolation"];ro=proof["readonly"];ns=proof["namespaces"]
    need(int(proof["cap_eff"],16)==0 and proof["no_new_privs"]=="1" and proof["connect_errno"]==101)
    for case in q["cases"]:
        need(case["pass"] and len(case["isolation"])==1)
        z=case["isolation"][0]
        need(z["namespaces"]==ns and z["readonly"]==ro and int(z["cap_eff"],16)==0 and z["no_new_privs"]=="1" and z["connect_errno"]==101)
else:
    need(q["target"]==target and q["connect_errno"]==101)
    ro=q["mount_readonly"];ns=q["namespaces"]
    need(q["uid_map"].split()==["0",str(host["uid"]),"1"] and q["gid_map"].split()==["0",str(host["gid"]),"1"])
need(all(ro[k] for k in ("/","/input","/control","/runtime")) and not ro["/out"])
need(all(ns[k]!=host[k] for k in ("user","net","mnt","pid")))
receipt={"status":"PASS","target":target,"actual_controller_tree":(e/"control-tree").read_text().strip(),"actual_result_sha256":sha(rp),"actual_exit":0,"mode":m,
        "host_namespaces":host,"actual_child_namespaces":ns,"proof_mounts":ro,"input_manifest_sha256":sha(e/(m+"-input-before.sha256")),
        "control_manifest_sha256":sha(e/(m+"-control-before.sha256")),"runtime_lock_sha256":(e/"runtime-lock.sha256").read_text().split()[0],
        "runner_binary_mapping":"host unprivileged uid/gid mapped to child root; CapEff zero and NNP, root/input read-only."}
(e/(m+"-admission.json")).write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
print("R211 ACTUAL SCOPED RESULT",m,q.get("test_passed",q.get("passed",1)),target["candidate"],target["controller"],receipt["actual_result_sha256"])
PY
