#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../R187-native-eval-code"
W=$(cd .. && pwd); P="$W/r200-retention-eval-prep"
FREEZE="$1"; FSH="$2"; AUTH="$3"; ASH="$4"; OUT="$5"
test "$(sha256sum "$FREEZE" | cut -d' ' -f1)" = "$FSH"
test "$(sha256sum "$AUTH" | cut -d' ' -f1)" = "$ASH"
test "$(sha256sum "$P/evaluator.py" | cut -d' ' -f1)" = "6677e5c2b63d4875fb07f1cfc134987c1617fb6d99c5e610f408f84ef696f5c4"
mkdir -p "$OUT"
exec 9>"$OUT/serial.lock"
flock -n 9
for i in 0 1 2 3 4 5 6 7; do
 for seat in 0 1; do
  for arm in P1 P2 P2R; do
   key="$i-$seat-$arm"
   if [[ -e "$OUT/$key" ]]; then echo "EXISTING_KEY_REFUSE $key"; exit 7; fi
   taskset -c 5 env KATATANK_ACTION_PROFILE=grid97-v1 KATATANK_FIRE_PROFILE=locked-flight-2p-v3 KATATANK_FEATURE_PROFILE=subcell-v2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/python" ../venv/bin/python "$P/evaluator.py" run --freeze "$FREEZE" --auth "$AUTH" --expected-auth-sha "$ASH" --index "$i" --seat "$seat" --arm "$arm" --out "$OUT"
   ../venv/bin/python - "$OUT/$key/result.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print('KEY',r['key'],'valid',r['valid'],'score',r['score'],'invalid',r['invalid'],'steps',r['steps'],flush=True)
PY
  done
 done
done
../venv/bin/python "$P/aggregate.py" --freeze "$FREEZE" --auth "$AUTH" --out "$OUT" > "$OUT/aggregate.json"
