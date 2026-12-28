# 2P development, not a release

Use only your offline, authorized maps and opponent. Never upload an opponent
source, shared library, account, private maps, seeds, trajectories or weights
to the public repository. Read `PROGRESS.json` before starting. Run from the
root of the checkout. The new files extend pinned KataGo; common original paths
must remain byte-for-byte unchanged. Do not merge to pristine master.

## What actually runs
- `duel_2p_train`: frozen public-input original residual net → simultaneous
  native-referee search → replay-verified marginal visits, placement and TD →
  original policy/value/TD loss methods + optimizer/Lookahead → saved model.
- `duel_2p_pool`: greedy **public observations only** for our policy; each
  opponent uses a fresh read-only user/network/PID namespace, limited memory,
  wall clock, mandatory hash-checked native core, no fallback. No official
  login, submission, network within opponent or privileged search at inference.
- `duel_2p_sparring`: stochastic own public policy actually plays the intact
  isolated opponent. Offline replay runs a frozen two-seat search **before**
  applying each recorded joint action. The hero's marginal visits are policy
  labels. Own target is the true terminal placement; opponent actions are
  neither imitation labels nor substituted for an adversary in hypothetical
  rollouts. Unlike canonical self-play, game actions are not sampled from
  search visits; a separately named reanalysis schema prevents conflation.
- The 2P paper trail includes file and ELF signatures, per-seat timers, private
  joint tape + terminal state hashes, legal visits, frozen and trained model
  fingerprints, sample counts, and both head hashes before/after.
- `duel_ledger` refuses mismatched seats, plots no invented confidence, never
  promotes itself and rejects leaked map IDs or invalid time/fallback claims.

## Reproduce
Cloud Linux x86_64 with compatible user namespaces, bubblewrap, util-linux,
gcc/g++, Git, CPU PyTorch 2.10.0, NumPy 2.2.6, packaging 25.0. Export
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Use your own private directory
containing maps in the JSON list format (map, two spawns, archive seed) and the
exact supplied opponent. Use **new** output names; old evidence is never overwritten.

```sh
python -m katatank.duel_2p_train --maps "$MAPS" --out "$R/self" --games 1 --threads 2
A="$R/self/cycle-0000/candidate.ckpt"
python -m katatank.duel_2p_pool --maps "$MAPS" --opponent "$OPP" --checkpoint "$A" --out "$R/a.jsonl" --start 6 --count 2
python -m katatank.duel_2p_sparring --maps "$MAPS" --opponent "$OPP" --base "$A" --out "$R/spar" --start 1 --count 2
B="$R/spar/candidate.ckpt"
python -m katatank.duel_2p_pool --maps "$MAPS" --opponent "$OPP" --checkpoint "$B" --out "$R/b.jsonl" --start 6 --count 2
python -m katatank.duel_ledger --baseline "$R/a.jsonl" --candidate "$R/b.jsonl" --base-checkpoint "$A" --candidate-checkpoint "$B" --train-report "$R/spar/report.json" --out "$R/verdict.json"
python -m katatank.duel_2p_diagnose --maps "$MAPS" --run "$R/spar" > "$R/hp.json"
```

Indices 0 and 1–2 above are training; 6–7 are repeatable **development**;
no one has run the blind acceptance gate. A future official-like test must
freeze the model, preregister independent unseen geometry and seeds, run both
seats, report all invalid games, compare to baselines, and avoid selecting or
training on the blind pool. Development data are not official wins.

## Audit and continuity
The additional Actions workflow runs on experiment pushes, pull requests to
katatank and manual dispatch. A pinned earlier comparator tests the original
file tree independently of this candidate. A separate read-only same-owner
controller is helpful but not an independent organization. An unchanged action
file on a non-default branch does not by itself schedule anything: GitHub only
registers cron from the default branch. Keep pristine master unchanged; use
an external read-only poller. Existing CodeQL and artifact hashes establish
neither algorithm equivalence nor playing strength. Necessary release blockers
are in PROGRESS.json. Carry forward verifiable findings plus open problems;
do not set 'complete' from test counts alone.

## Frozen follow-up gate

Set `KATATANK_REQUIRE_CLEAN=1` from a clean reviewed commit. New pool runs
store the re-readable complete action tapes next to the JSONL, source commit,
tree and dirty flag, calibrated referee hash, spawn/seed/map identity and
training map history. Verify two new logs with `duel_frozen_gate` (options
`--maps --base-log --candidate-log --base --candidate --expected-tree --out`).
Old S0/S1 development runs do not meet that additional provenance requirement
and are not upgraded retroactively. `duel_labels` checks a recorded root's
joint counts when available and reports target diversity; the old S1/S2 shards
only preserve the marginal rows (not independently reconstructible joint roots).
The offline diagnostic can also advance a shadow copy of the same calibrated
referee one physics frame at a time. It requires identical native state bytes
at every decision, then counts projectile IDs and zone-damage counters. These
private diagnostic fields are never passed to the live policy.

## Self-fire safety is mandatory, not a free win

`KATATANK_FIRE_PROFILE=instant-contact-2p-v1` uses only public 2P observations.
It is a deliberately narrow **training and inference** action subset, not a
change to the official game. Only stationary, nonturning shots **before the
first zone shrink** with guaranteed immediate enemy contact qualify in the local
calibrated rules: regardless of unknown firing cooldown and enemy steering in
the next four frames, the moving enemy remains within the muzzle contact radius,
the stationary shooter cannot be pushed, and the barrel, first projectile step
and opponent path have sufficient wall clearance. No certification if any own
projectile is already active. All other shots abstain. The same mask is applied
by both the self-play encoder and public deployed evaluator. Initial opponent
traces may contain moves not in this restricted action set: they are recorded
behavior, not action targets. Start from a fresh game. The guard does not erase
preexisting projectiles and makes no claim about unverified server physics.
If it avoids damage only by not firing, reject it as a strength improvement.

Use `duel_rule_contract` to read the pinned calibration, `test_duel_self_damage`
for the one-wall/no-wall pair, `test_duel_fire_certificate` for four hidden
possible release frames, opponent move/turn/fire, and negative controls.
`duel_safety_gate` replays each saved tape against unchanged C and a separately
compiled event observer, verifying every decision's state, shot ID, owner,
victim and bounce count. Any self-hit, own-shot death, invalid game or untracked
projectile fails the gate; zero opponent hits can still pass this narrow safety
component but are never considered promotion. Test and report both.

`duel_curriculum` uses real W/D/L and original training losses, with separate
sources for self-play, experimental idle and patrol practice, and replayed real
Baby matches. Its split is private map index 3 self-play, 4 and 5 practice,
1–2 real opponent training, 6+ development. No additional Baby matches are
claimed when original tapes are reanalysed. The scripted actors are NOT
competitive Baby substitutes. The mix itself is an explicit port adaptation,
not an algorithm copied from KataGo.

## Executable next-round protocol

The project owner allows reference to public high-level play and selected
initial parameters only with attribution, referee verification and independent
testing. This round used no Baby parameters or weights. Its taped actions
merely reproduce already played games; learner labels come from our search,
actual terminal scores, or isolated physics counterfactuals.

From the repository root, run the following with absolute private paths:
```sh
python -m katatank.duel_feedback status --store "$PRIVATE/round-queue"
python -m katatank.duel_cycle --recipe "$PRIVATE/next-repair.json" --store "$PRIVATE/round-queue"
```
The reviewed `timing-physics-v1` recipe consumes an open NO_FIRE claim, trains
the fire/hold contrast, runs native paired games, verifies own-shot events,
derives per-decision attribution, hashes each artifact, then finishes its
receipt even if a gate is red. It never modifies source, remote repos or
rankings by itself. Run files use exclusive directories. When a new repair
requires code, use a separately reviewed development branch and negative tests,
then bind that source to the new queue receipt. Claims alone do not close issues.
Independent scope authorization and live-source divergence may still block release.

- `duel_fire_funnel`: raw, unmasked network intent vs effective actions,
  ordered mutually exclusive window failures, actual requests and emitted
  projectiles. Cooldown/available slots are **offline diagnostics only**.
  Deployment has no root searches in an NN-only run: those visit counts are
  **absent**, not made up. Training NPZ root visits are summarized separately.
- `duel_timing`: a new, explicitly port-specific binary timing objective on
  the existing head along with the actual KataGo policy/value/TD and optimizer.
  `duel_timing_head` separately fits own public geometric features. Isolated
  synthetic tests are not native-opponent wins.
- `forward-contact-2p-v2` bounds all possible four release frames and
  short-flight opponent reach before any bounce. `locked-flight-2p-v3`
  also allows stationary releases verified for the complete possible life
  for every release frame on a synthetic world rebuilt exclusively from public
  observations and the pinned calibrated game's C rules. It requires the
  shooter not to move until that own projectile disappears. Enemy reach after
  each frame includes all four wall projection passes; uncertain paths abstain.
  Unsupported, unverified server rules are excluded. Both profiles are
  experiments and cannot be promoted on safety alone.
