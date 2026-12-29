#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../R187-native-eval-code"
W=$(cd .. && pwd); P="$W/r197-final-eval-prep"
AUTH="$1"; EXPECTED="$2"; OUT="$3"
test "$(sha256sum "$AUTH" | cut -d' ' -f1)" = "$EXPECTED"
test "$(sha256sum "$P/freeze.json" | cut -d' ' -f1)" = "f6fd20c84c05f8025f652562e2e3229045c49bbe20cd2588a3c0478dc3fa0b8a"
test "$(sha256sum "$P/evaluator.py" | cut -d' ' -f1)" = "aab33c2e0c2c3252d97c2f3d66589bb11a7ccfe768c1d86834e656e95139e70f"
test "$(sha256sum "$W/r197-g1-learner-independent-audit/report.json" | cut -d' ' -f1)" = "7d005912e1ab1a13773638d9846e0fbef113148e0e183496b531838943a24617"
test "$(sha256sum "$W/r197-g0-learner-independent-audit/report.json" | cut -d' ' -f1)" = "16f60755a7e87b988e5375151b2006618965c5eb6fbd55be99b738ca19d8120f"
mkdir -p "$OUT"
exec 9>"$OUT/serial.lock"
flock -n 9
for i in 0 1 2 3; do
 for seat in 0 1; do
  for arm in P0 P1 P2; do
   key="$i-$seat-$arm"
   if [[ -e "$OUT/$key" ]]; then echo "EXISTING_KEY_REFUSE $key"; exit 7; fi
   taskset -c 5 env KATATANK_ACTION_PROFILE=grid97-v1 KATATANK_FIRE_PROFILE=locked-flight-2p-v3 KATATANK_FEATURE_PROFILE=subcell-v2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/python" ../venv/bin/python "$P/evaluator.py" run --freeze "$P/freeze.json" --auth "$AUTH" --expected-auth-sha "$EXPECTED" --index "$i" --seat "$seat" --arm "$arm" --out "$OUT"
   ../venv/bin/python - "$OUT/$key/result.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
print('KEY',r['key'],'valid',r['valid'],'score',r['score'],'invalid',r['invalid'],'steps',r['steps'],flush=True)
PY
  done
 done
done
../venv/bin/python "$P/aggregate.py" --freeze "$P/freeze.json" --auth "$AUTH" --out "$OUT" > "$OUT/aggregate.json"
