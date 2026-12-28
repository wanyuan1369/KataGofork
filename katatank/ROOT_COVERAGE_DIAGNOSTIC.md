# Root exploration coefficient: opt-in distribution diagnosis, not training

Audited upstream 74ba865fe380a9b5805749a2feae04c693c4bda5, pristine fork
7c2d949c89872bcb040e8ee1189cd3193ee4a3bb and candidate base
d62958885ddf69f8ef701408e100e615b5f4b1ae have these identical original blobs:

| Path | Blob |
|---|---|
| cpp/search/searchexplorehelpers.cpp | e650110f411ff325e064ab428953e32578e3f016 |
| cpp/search/searchresults.cpp | 645e4e32102078e41ebde6698de0f2b54110070f |
| cpp/search/searchparams.cpp | 17075ef29510328e10bbc9381b2e763559c685ae |
| cpp/configs/training/selfplay1.cfg | 100a60d9cd5a4c43bc3cd4f47f2521cfad4013fb |
| cpp/program/play.cpp | 0cf3f02e5c6cdfec4a1d42574006e51169e41010 |

The default constructor coefficient is zero; selfplay1.cfg:148 explicitly sets
two. Only that coefficient is projected in this diagnostic. No claim that
all other training config, root noise, symmetry, final selection, or search
parallelism are the original Go engine. The Python ctypes Params is
numVirtualLossesPerThread, winLossUtilityFactor, staticScoreUtilityFactor,
dynamicScoreUtilityFactor, futileVisitsThreshold,
rootDesiredPerChildVisitsCoeff,wideRootNoise; index five (zero-based) is
assigned by name after validating the exact config blob.

SimultaneousSearch._select calls the original compiled
getExploreSelectionValueOfChild bridge; root existing child weight below
the threshold sqrt(policy * totalChildWeight * coefficient) returns 1e20
during search. Original new child scoring does not contain this coverage
rule. Original weighting and virtual losses are retained through the bridge.
WaveSearch uses inherited constructor and _select, both through sequential
leaf_batch=1 and through _reserve with actual marginal virtual reservations
for leaf_batch>1. No alternate batched setting overrides this field.

## Why these measured visits may not be fed to training

Official Play::extractPolicyTarget (play.cpp:917) calls
getPlaySelectionValues for the node, using scaling to at least 10, and
converts rounded values to int16. This is NOT raw visit counts.
searchresults.cpp first computes edge-associated child weights, chooses
the non-LCB best child, computes retrospective desired weights for other
root children using getReducedPlaySelectionWeight, then applies LCB when
configured, subtract/prune and scaling. The reduction invokes original
selection-value inverse with a single child utility and actual associated
edge and child statistics (searchexplorehelpers.cpp:229).

This port aggregates seat/action marginals across many opposing joint
actions, rather than a Go child with a unique successor. Independent marginal
weight reduction can break the joint-count provenance: measured support
only (A,X)=5 and (B,Y)=5 cannot have independently reduced marginals
seat0 [5,1], seat1 [1,5], even though totals agree. The current search_data
and training pipeline demand raw joint/marginal equality. No exact adapted
retrospective simultaneous target, joint support weighting, or LCB is
claimed. Therefore the experimental profile is deliberately rejected by
search_decision before training tape creation, even though direct
diagnostic .run() can measure genuine visits. Do not reinterpret forced
selection event counts as policy-supervision labels.

A future port must specify a consistent target over joint support or an
explicitly adapted opponent-conditioned marginal target, and prove the
new target pipeline separately from raw count reproduction. No official
Go source changed.
