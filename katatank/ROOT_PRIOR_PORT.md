# Offline opt-in root policy temperature/Dirichlet bridge
The original helper blob is pinned in duel_root_prior.py. The compiled excerpt
uses original KataGo computeDirichletAlphaDistribution, addDirichletNoise,
root temperature arithmetic and Rand. The game action mask comes from
the existing public encoder, not probability positivity. No Go board-time
half-life interpolation, hint locations or avoidMove rescaling are imported.
Temperature is explicit and the owner of each experiment chooses two distinct
uint64 seeds; these streams are not the main game's joint action RNG.

Use RootPriorSimultaneousSearch or RootPriorWaveSearch with a caller-owned
RootPriorContext. Existing default classes are not changed. Root policy is
copied only when depth=0 creates a new node; existing roots and child policies
retain the evaluator's copies. Raw normalized float64, original arithmetic
float32 input, post-temperature, alpha fraction, final applied policy, mask,
temperature/noise configuration, seed, noise-call ordinal and bridge binary hash
are recorded. Recreate the two streams at the same seeds and process rows in
root-call order to replay. An aborted context must be discarded. Persist this
trace externally in collection/evidence; existing NPZ collectors are unchanged.
No score utility, forced-playout or play-selection postprocessing is altered.
A temperature of 1 without noise is an exact identity on the current float64
search prior. Do not treat results as full KataGo configuration or strength.

Tests: python -m unittest -v katatank.test_root_prior_search
Private root diagnostic: KATATANK_FEATURE_PROFILE=subcell-v2
KATATANK_FIRE_PROFILE=locked-flight-2p-v3 KATATANK_REQUIRE_CLEAN=1
python -m katatank.duel_root_prior_audit --workspace PRIVATE_ROOT --out NEW_DIR
