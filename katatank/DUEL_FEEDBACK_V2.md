# 2P private feedback v2 (no release promotion)
Two distinct bounded repairs are executable. `NO_FIRE / timing-physics-v1` retrains the own KataGo backbone with legal timing fixtures. `NO_WINDOW / public-forward-physics-v3` keeps its source-bound weights frozen and uses the existing public movement/certification wrapper (zero optimizer updates, not NN-only). For the latter, include weight_origin (original checkpoint training report), baseline_checkpoint, baseline_log, dev_maps, opponent, ci, new round_id, matching scope and map_start=0,map_count=8 in the private recipe. Both arms need complete predeclared seat/seed/map data. Reproduce the hybrid per decision before counting a window or actual shot. Neither recipe promotes solely on no self-damage.
`evidence-recheck-v1` is a binding for manual evidence reconciliation; there
is no automatic repair for arbitrary source-code defects, native wins, or CI.
No website submission, GitHub protection changes, automatic merge, or blind-map
access is performed. Existing frozen v1 receipts remain historical facts; a new
v1 manifest cannot make the queue green. v2 finalization updates the queue schema,
preserves issue history, but an incomplete round demotes earlier green issues to
`unknown` and returns them to the next queue.
 
## Evidence and continuation
Use a **new** round ID; do not modify a prior manifest. Existing v1 private
queue revisions can be consumed by the v2 runner with a new v2 lease:
`python -m katatank.duel_cycle --recipe PRIVATE/new-recipe.json --store PRIVATE/round-queue`.
A recipe includes explicit scope, round ID, issue, repair, maps and input files.
The runner checks private-root paths before claiming, claims exactly one active
round, persists step exit/log SHA even on a subprocess timeout, and emits an
immutable receipt and next-task list. The claim binds the exact recipe bytes
and round ID; identical claims are idempotent, conflicting claims reject.
The exclusive output directory prevents simultaneous identical runs.
A killed process or filesystem error between claiming and receipt publication
can still leave an active lease. Do **not** clear/reset the queue blindly.
Inspect persisted claim/steps and finalize that same claim with a truthful
failure manifest under a new recovery process. A pending receipt can recover
when the queue already points to that revision (covered by a negative test).
Automatic arbitrary mid-step resume and abandoned-lease recovery are not implemented.

A v2 evidence manifest binds candidate/baseline result hashes, checkpoint
identity, each clean run's tape hash and canonical action trace hash, call count,
and candidate decision trace hash with map/seat/tick/fire/full coverage. The
safety producer also reports the SHA of the exact candidate result file.
These are structural checks; they do not prove the underlying execution was
honest, nor do they replace independent referee replay or blind testing.

## CI/control gates
The v2 CI record requires exact candidate commit and tree, successful normalized
mandatory job keys (see CI_REQUIRED in duel_feedback.py), executed_jobs equal
to the recorded job count, and positive live/independent semantics. Read the exact run with `python -m katatank.duel_ci_snapshot --run RUN --commit SHA --out PRIVATE/new-ci.json`. This fixed-repository, branch- and workflow-bound read checks the commit tree, reported job set, actual job steps and outcomes over verified HTTPS. It cannot create a separate organizational attestation. An unexplained startup failure
must block; the observed GitHub run's email-verification error requires the
account owner/authorized run actor to resolve it. Merely changing YAML cannot
solve that actor verification issue. Do not invent normalized successes.
SELF_HIT cannot close without an additional independent controls record,
bound to exact candidate commit/tree and the archived raw control log's SHA.
The recognized fixture labels are wall-reflection-positive, clear-lane-negative,
self-reflection-rejected. The filename is relative to the private manifest root.
These fields improve evidence linkage, not cryptographic authentication;
a trusted external controller/attestation and its verification are still needed.
Hashing a self-authored assertion is not independent verification.
 
Unit tests are synthetic contract controls (including positive and independent
single-factor negative fixtures); no match or native opponent is run by them.
Re-execute a v2 batch against real frozen code and use the actual CI result
before reporting any task closed. A local contract-test pass does not imply an
Actions pass, victory, safety over all maps, or competitive readiness.

The fixed audit-control staging run is a separate scope: run 51934882000, SHA 27fd3bad, job 160572084587. Its actual staging step must have passed. The design-only staging skip on a candidate push is not approval: that candidate separately must execute/clear three independent semantic/integrity/optimizer jobs, the live diff and verdict. The original staging check does not resolve the experimental-branch ancestry restriction.

Executable receipts require a hashed steps.json and log for every predeclared phase. Missing, altered or timed-out phase blocks verification even if output files exist. Original failed match data remain for diagnosis.

The assessment subject binds every result to code/weight/wrapper. A hybrid can close its own firing/window issues; a separate NN_ONLY_FIRE issue stays open.

## Fourth vetted recipe, retrospective audit

`subcell-root-own-transfer-v1` binds the real frozen own-data learning ablation, including initial parameters, 239 genuine root rows, 696 differently sourced auxiliary rows, two frozen checkpoints and both model-head changes. In S7Q4, `archive_ingest=true` reads the original normal-start 32 records, computes independent derived replay receipts, and must report zero new games and zero optimizer steps; it can never approve a strength promotion. The old matchup code and new verifier code remain distinct. Both arms' actual network selections and C terminals are rechecked.
Only a new recipe held to the same exact development roster and backed by a fresh issue/evidence digest may enter the next execution. The current R59 planner also verifies specific staged S7Q4 diagnostics; fully paired observed outcome, closeness and absence/presence of a real pre-damage window determine the assigned experiment, not a memorized text recap. A checksum and owner-controlled review do not prove independent external verification. Do not interpret R58 CI failure or the one timed-out archived row as passing.
