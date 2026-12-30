#!/bin/bash
# Trusted independent controller setup. Network only in this outer setup;
# no candidate or runner code executed here. All artifacts pinned.
set -euo pipefail
umask 022
D="$(cd -- "$(dirname -- "$0")" && pwd -P)"
REPO="$(git -C "$D" rev-parse --show-toplevel)"
WORK="${RUNNER_TEMP:?}/r211-${GITHUB_RUN_ID:?}-${GITHUB_JOB:?}-${GITHUB_RUN_ATTEMPT:?}"
BASE=1fff877cb46e060ba699200e624964dd10a56048
CANDIDATE=85f194dc7ab880a4af7b0fdbcbe0c12e62bc5e38
TREE=18765c4b4716350dcc4ce1ebddfbf0e06911a5a6
OFFICIAL=16c74994afef323d2de715f671547410fe948504
FORK=7c2d949c89872bcb040e8ee1189cd3193ee4a3bb
# Prefix all output evidence before failure. Never reuse an existing test directory.
test ! -e "$WORK"
mkdir -p "$WORK/evidence" "$WORK/input/fixtures" "$WORK/control" "$WORK/runtime" "$WORK/out" "$WORK/download"
exec > >(tee "$WORK/evidence/setup.log") 2>&1
test "$GITHUB_REPOSITORY" = wanyuan1369/KataGofork
test "$GITHUB_EVENT_NAME" = push
test "$GITHUB_REF" = refs/heads/audit-control-katatank-2p-r211-public
test "$(git -C "$REPO" rev-parse HEAD)" = "$GITHUB_SHA"
test "$(git -C "$REPO" rev-parse HEAD^)" = "$BASE"
test "$(git -C "$REPO" rev-parse "$BASE^{tree}")" = 6aac90d7f74352b711021dd572aa455b5cc8ca80
# Exact addition scope, no previous controller files altered by this commit.
git -C "$REPO" diff-tree --no-commit-id -r --no-renames --name-status "$BASE" HEAD > "$WORK/evidence/control-delta.tsv"
awk -F '\t' '$1!="A"{exit 1} {print $2}' "$WORK/evidence/control-delta.tsv" | LC_ALL=C sort > "$WORK/evidence/control-paths.txt"
cmp "$D/control-paths.txt" "$WORK/evidence/control-paths.txt"
(cd "$D" && sha256sum -c control-content.sha256) | tee "$WORK/evidence/control-hashes.log"
printf '%s\n' "$GITHUB_SHA" > "$WORK/evidence/control-commit"
git -C "$REPO" rev-parse HEAD^{tree} > "$WORK/evidence/control-tree"
sha256sum "$D/runtime-lock.json" > "$WORK/evidence/runtime-lock.sha256"
# Setup host git is not an executed test dependency. Record executable bytes.
G="$(realpath "$(command -v git)")"; "$G" --version; sha256sum "$G" | tee "$WORK/evidence/setup-git.sha256"
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_NO_REPLACE_OBJECTS=1 GIT_OPTIONAL_LOCKS=0 GIT_TERMINAL_PROMPT=0
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES GIT_CONFIG_COUNT || true
"$G" init --bare --quiet "$WORK/source-objects.git"
"$G" -C "$WORK/source-objects.git" fetch --no-tags --depth=1 https://github.com/wanyuan1369/KataGofork.git +refs/heads/katatank-2p-baby7-20261228:refs/audit/candidate
"$G" -C "$WORK/source-objects.git" fetch --no-tags --depth=1 https://github.com/lightvector/KataGo.git +refs/heads/master:refs/audit/official
"$G" -C "$WORK/source-objects.git" fetch --no-tags --depth=1 https://github.com/wanyuan1369/KataGofork.git +refs/heads/master:refs/audit/fork
g() { "$G" -C "$WORK/source-objects.git" "$@"; }
printf 'candidate=%s\nofficial=%s\nfork=%s\n' "$(g rev-parse refs/audit/candidate)" "$(g rev-parse refs/audit/official)" "$(g rev-parse refs/audit/fork)" | tee "$WORK/evidence/source-refs"
test "$(g rev-parse refs/audit/candidate)" = "$CANDIDATE"
test "$(g rev-parse "$CANDIDATE^{tree}")" = "$TREE"
test "$(g rev-parse refs/audit/official)" = "$OFFICIAL"
test "$(g rev-parse refs/audit/fork)" = "$FORK"
# Check the old unsafe runner only by object identity, never fetch its executable contents into jail.
test "$(g rev-parse "$CANDIDATE:katatank/r2091_research_source/manifest_row_plan_fixture_runner.py")" = baf1e277f6cbffd0a37e469f8a635d9c5f86aa1f
test "$(g rev-parse "$CANDIDATE:katatank/manifest_row_plan.py")" = ff43fcc3d2203a867e210bbf8a9e1cfbc3cda3bb
test "$(g rev-parse "$OFFICIAL:python/shuffle.py")" = d5b9bb32db97719e0fb189c193bda89efbb05dc8
test "$(g rev-parse "$FORK:python/shuffle.py")" = 25c11680e0a61f47c3863e8ebf67464505d30cd1
g show "$CANDIDATE:katatank/manifest_row_plan.py" > "$WORK/input/manifest_row_plan.py"
g show "$OFFICIAL:python/shuffle.py" > "$WORK/input/official-shuffle.py"
g show "$FORK:python/shuffle.py" > "$WORK/input/fork-shuffle.py"
cp "$D"/{registration-public.json,bindings-public.json,synthetic_npz.py,safe_runner.py} "$WORK/input/"
cp "$D"/{module_suite.py,boundary_suite.py,isolation_probe.py,public-dummy-registry.json} "$WORK/control/"
(
 cd "$WORK/input"
 printf '%s  %s\n' c653ae37c3e0a7be7892916d6a2617b778916e5f6a217c79c5dc305171891654 manifest_row_plan.py 651ea7499001aea35d1c2c7a101d61520d7d8a9b2b890f17d934f4e23133725d official-shuffle.py e8dc0c8ae84ebd595066c5befe11cf366cfaddfb993cc843bc2400681f2fbb2b fork-shuffle.py 219c8e21f99be0d8c0b75de72a91fd172e052010c5389ae6ee25638b300856c4 registration-public.json bf7379ca114b8012d276e5c53503ed4f8e65ed545d38d88c79d94e75305c098e bindings-public.json cd9b5dece0bb70fa1c7117e8422724214b46d304a5b4d3543d660da45006fd15 synthetic_npz.py de3f7e4ef7587a1e2a417f61c35b6e2a6f6b63a445bb147cc72cba2e043f514a safe_runner.py | sha256sum -c -
) | tee "$WORK/evidence/fixed-source-hashes.log"
# Public fixture variants: real missing file and real symlink outside /input.
mkdir -p "$WORK/input/repo" "$WORK/input/r211-boundary/t13/r209-registration" "$WORK/input/r211-boundary/t14/r209-registration" "$WORK/input/r211-boundary/t27a/r209-registration"
printf '{}' > "$WORK/input/r211-boundary/t14/r209-registration/registration.json"
# T14 canonicalizes hard path before primary registry digest; public dummy only.
mkdir -p "$WORK/input/r211-boundary/t14/r209_1-registration"
printf '{}' > "$WORK/input/r211-boundary/t14/r209_1-registration/registration.json"
ln -s /control/public-dummy-registry.json "$WORK/input/r211-boundary/t27a/r209-registration/registration.json"
# Exact public release and wheel, not a floating setup-python runtime or arbitrary pip resolver.
test "$(uname -m)" = x86_64
grep -qx 'VERSION_ID="24.04"' /etc/os-release
PARCH="$WORK/download/python.tar.gz"
WHEEL="$WORK/download/numpy.whl"
curl --fail --location --retry 2 --max-time 180 'https://github.com/actions/python-versions/releases/download/3.12.16-40260402378/python-3.12.16-linux-24.04-x64.tar.gz' -o "$PARCH"
printf 'dec61ed20cd3e71143f1642ef9966945dea8ae4f3e96b306205a710da4f2191a  %s\n' "$PARCH" | sha256sum -c -
curl --fail --location --retry 2 --max-time 180 'https://files.pythonhosted.org/packages/b6/23/2a1b231b8ff672b4c450dac27164a8b2ca7d9b7144f9c02d2396518352eb/numpy-2.3.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' -o "$WHEEL"
test "$(wc -c < "$WHEEL")" = 16606086
printf '0d8163f43acde9a73c2a33605353a4f1bc4798745a8b1d73183b28e5b435ae28  %s\n' "$WHEEL" | sha256sum -c -
sha256sum "$PARCH" "$WHEEL" | tee "$WORK/evidence/download-hashes"
tar --no-same-owner --no-same-permissions -xzf "$PARCH" -C "$WORK/runtime"
printf 'a9daa2903823e8bc0ce562bcf07be5a9ae27cf5d9d6dccf492438f0a310c0982  %s\nb3e907bf0aab560bf49d5f15d24f7e262e74c048143fd5e1d4d95ef80619ac1c  %s\n' "$WORK/runtime/bin/python3.12" "$WORK/runtime/lib/libpython3.12.so.1.0" | sha256sum -c -
# Wheel has no .data layout; exact bytes were checked before extraction.
unzip -tq "$WHEEL" >/dev/null
unzip -q "$WHEEL" -d "$WORK/runtime/lib/python3.12/site-packages"
sha256sum "$WORK/runtime/bin/python3.12" "$WORK/runtime/lib/libpython3.12.so.1.0" | tee "$WORK/evidence/runtime-hashes"
PYTHONHOME="$WORK/runtime" LD_LIBRARY_PATH="$WORK/runtime/lib" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 "$WORK/runtime/bin/python3.12" -B -c 'import sys,numpy; print(sys.version, numpy.__version__); sys.exit(0 if sys.version_info[:3]==(3,12,16) and numpy.__version__=="2.3.5" else 1)'
# Trusted public fixture recipe, not candidate code; generated zero rows only.
PYTHONHOME="$WORK/runtime" LD_LIBRARY_PATH="$WORK/runtime/lib" PYTHONDONTWRITEBYTECODE=1 "$WORK/runtime/bin/python3.12" -B "$WORK/input/synthetic_npz.py" "$WORK/input/fixtures" | tee "$WORK/evidence/fixture-recipe-result.json"
(
 cd "$WORK/input/fixtures"
 printf '%s  %s\n' b9d0e59d5ee0ab7263bdc97443191b2d1f862a3db6318844955d5ebc7e7c7947 old.npz c136c3d67f75be27e8bae0e8d03a8977b04d1b084a1f573e13967fb8ca2b2734 middle.npz cada21e542ae217a5be0d072542c10b15991eec0c7856c8299d474a5523752da new.npz 6980a6224b5dce916a6822e412c36915fbc29c789b5a907d5136bc98b338c3aa broken.npz | sha256sum -c -
) | tee "$WORK/evidence/fixture-hashes.log"
# Record actual regular input and control byte fingerprints before isolation.
(cd "$WORK/input" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/evidence/input-before.sha256"
(cd "$WORK/control" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$WORK/evidence/control-before.sha256"
find "$WORK/input" -type l -printf '%P -> %l\n' > "$WORK/evidence/public-symlinks"
printf '{"candidate":"%s","candidate_tree":"%s","official":"%s","fork":"%s","controller":"%s","run":"%s","job":"%s"}\n' "$CANDIDATE" "$TREE" "$OFFICIAL" "$FORK" "$GITHUB_SHA" "$GITHUB_RUN_ID" "$GITHUB_JOB" > "$WORK/evidence/target.json"
echo "R211_WORK=$WORK" >> "$GITHUB_ENV"
