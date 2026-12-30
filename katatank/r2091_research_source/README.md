# R209.1 opt-in row planner (non-promotion research checkpoint)

This is one isolated storage-planning component. It is **not** connected to the default 37-action actor, trainer, disk window, Go history reader, or existing workflows.

- Exact original source: official 16c74994 vs fork 7c2d949. Original window helper is unchanged; the upstream fix retains readable excluded rows for history/window, excludes them from eligible samples and decrements the original row position. Missing prefix offset is original scalar math, already present in the fork.
- New opt-in API verifies the external trusted manifest digest, actual NPZ header/count/content, contiguous half-open intervals and independently supplied prefix receipts. The external digest/receipt authority remains a trust boundary. This is not a replacement for the complete upstream CLI, filesystem discovery, RNG entropy stream, sharding, or existing trainer.
- Actual fixed local R209: 8 positives, 4 old/live source fixtures, 36 registered negatives, 4 supplementary schema negatives. Separate reviewer additionally executed 13 original AST comparisons and found a direct unverified preview boundary.
- Actual fixed local R209.1: all prior 52 semantic cases equal, 580 deterministic refs, 18 new interface negatives, six allocation traps zero. Recomputed public preview requires manifest; private helper checks actual count and cap before allocation. The old R209 defect is retained. Of old fixture files 324 were byte-exact, 12 differed only by logged absolute path, 2 by duplicate-ZIP appended member timestamp and corresponding manifest SHA; payloads/rejection agree.
- No real match, search, optimizer step, BabyModel-7 win or deployment. No claim of complete KataGo parity. Original/fork upstream drift and independent path review remain open.

The frozen runner is deliberately stored outside ordinary test filename discovery. It was executed as a standalone fixture runner using an owner-authorized, separately retained evidence folder. Raw NPZ fixture archives, weight files and private evidence links are not committed. To reproduce using the exact retained artifacts, put both frozen source files in a temporary source directory with these names, retain the exact original archive/report/registrations and four pinned Git objects in the evidence root, then run:

```sh
mkdir -p "$STAGE"
cp katatank/manifest_row_plan.py "$STAGE/manifest_row_plan.py"
cp katatank/r2091_research_source/manifest_row_plan_fixture_runner.py "$STAGE/test_manifest_row_plan.py"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 python -B "$STAGE/test_manifest_row_plan.py" "$EVIDENCE/r209-registration/registration.json" "$EVIDENCE" "$NEW_EMPTY_OUT" "$EVIDENCE/r209_1-registration/registration.json"
```

The command refuses mismatched registration/source/archive hashes. The historical fixtures use authenticated synthetic prefix receipts; they do not resolve missing real history. See SOURCE.json for exact source/test fingerprints and NEXT.json for outstanding review items. Existing audit rules must not be weakened or a skip reported as success.
