# Optional behavior-temperature layer

This module is separate from training-policy postprocessing, search, and deployment.
It is not automatically called by the existing port. All sample calls must provide
temperature and only_below_prob explicitly. The caller may supply a known
uniform variate u in [0,1). For a deterministic argmax no draw is consumed;
for a stochastic distribution without u the function reports probabilities
but no chosen action. No actual historical behavior action or RNG is inferred.

## Original boundaries (pinned Git blobs)
- cpp/search/searchresults.cpp: getChosenMoveLoc() obtains
  getPlaySelectionValues(..., scaleMaxToAtLeast=0) and then chooses from those
  relative values with chooseIndexWithTemperature(nonSearchRand, ...).
- cpp/program/play.cpp: runBotWithLimits() disables LCB **for self-play
  behavior** before runWholeSearchAndGetMove, restores original LCB setting
  afterward; extractPolicyTarget() separately uses scaleMaxToAtLeast=10,
  max cap and int16 rounding. The two vectors must not be substituted.
  Score-center presearch and altered visit/noise settings can affect the tree.
- cpp/search/searchhelpers.cpp: chooseIndexWithTemperature treats <=0
  relative weights as zero mass. For temperature<=1e-4 with
  onlyBelowProb>=1, first max in candidate order wins, and no RNG draw.
  Otherwise normalized processed relative weights are obtained by the
  original log-threshold transformation, not always a uniform power of
  visits: probabilities below an onlyBelowProb threshold alone are damped;
  at exact temperature zero and threshold<1, below-threshold mass vanishes
  while above-threshold relative probabilities remain and are sampled.
- cpp/core/rand.h: nextUInt(relProbs,n) multiplies a uniform nextDouble
  value by the sum, scans by strict cumulative > d, and falls back to the
  last positive entry for rare rounding at the upper edge. The oracle
  replaces only the uniform source with fixture u, not KataGo's actual
  combined RNG state or seed.
- cpp/game/boardhistory.cpp: getCurrentTurnNumber() =
  max(0,initialTurnNumber+moveHistory.size()); interpolateEarly uses
  value+(earlyValue-value)*0.5^((turn/halflife)*19/sqrt(x_size*y_size)).
  cpp/configs/training/selfplay1.cfg sets early=.75, late=.15, halflife=19.
  cpp/program/setup.cpp defaults onlyBelowProb=1 when absent. Those units
  are Go turns and board intersections. Tank decisions at 15 Hz, simultaneous
  seats, arena dimensions, raster sizes and pregame frames have no proved
  equivalent. go_temperature requires explicit time and board-area mapping,
  has no Tank default, and is optional; the test uses only fixed values.
- The same interpolateEarly also drives a **different root prior**
  temperature (selfplay1.cfg early1.25, late1.1). The optional
  root_prior_temperature implements only that positive-policy transform
  (with float32 intermediates and explicit mask). It preserves negative
  sentinels and legal zeros. It does not apply root Dirichlet, hint,
  avoid-move rescale, pass suppression, human SL policy mixing, opening
  randomized policy moves, or root symmetry differences. Selfplay1.cfg
  enables root noise (concentration10.83, weight.25), but this helper does
  not recreate it or any search tree.
- getPlaySelectionValues() can resort to direct legal root prior when no
  children and direct policy moves allowed, or use raw policy on its current
  candidates when max selection weight<=1e-50. If that fails it returns false
  (chosen loc null). prepare_legal_weights exposes only an explicit
  legal-prior fallback over the supplied candidate mask. It never expands
  candidates, guesses uniformly, relaxes a Tank certification mask, or
  treats a tensor-zero prior as a disallowed action; the bool mask is
  authoritative, and negative sentinel only provides an extra veto.
  This is a stated strict adaptation, not an implementation of Go pass/hint
  relaxation. It receives already prepared selection weights, does not
  reproduce reduction, chosenMoveSubtract/Prune or LCB (other modules).

## Integration boundary
Use sample_behavior with explicit raw_action_sampling_counts=behavior_weights,
legal_mask=legal, candidate_mask=existing_candidates,
prior_with_negative_sentinels=known_prior, allow_legal_prior_fallback=False,
temperature=explicit_T, only_below_prob=explicit_threshold,
known_random_variate=explicit_uniform.

The supplied behavior weights should represent LCB-disabled behavior
selection in the original self-play setting, if the caller actually has
such weights. If raw edge visits are supplied instead, the run is a
temperature-only **ablation**, not equivalent to the full original
getPlaySelectionValues path. The diagnostics preserve raw selection
weights, separately prepared masses and normalized distribution, sampled
candidate, actual recorded behavior action, target and Q. provenance_record
must always receive the real recorded action independently, and may use
counterfactual samples without modifying it. A historical search count
alone cannot establish what action was sampled or which random draw.

The scalar C++ oracle extracts pinned source blocks verbatim and adapts
only the random uniform input. Tests cover threshold boundaries, zero and
positive temperature, first ties, negative/zero weights, masked positives,
legal-prior fallback, no-selectable-mass, raw-target/Q preservation, explicit
Go schedule, distinct root prior, and over 10,000 native comparisons. The
existing-root fixture reads a few original own training NPZs and tapes
without running matches, search, learning, or altering any files.
