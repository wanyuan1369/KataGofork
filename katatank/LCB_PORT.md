# Restricted 2P play-selection LCB adapter (not integrated)

## Pinned source and ordering

Source is the unchanged KataGo fork baseline
`7c2d949c89872bcb040e8ee1189cd3193ee4a3bb`. The already retrieved
canonical master `74ba865fe380a9b5805749a2feae04c693c4bda5` has byte-identical
three relevant source files:

| Source | Git blob | SHA-256 |
|---|---|---|
| cpp/search/searchresults.cpp | 645e4e32102078e41ebde6698de0f2b54110070f | e319b39ccd8c8bafb54a92759baebbd0fc9aab7160d843adfaa5ed69b8594ecd |
| cpp/search/searchhelpers.cpp | 45c467c60df3667795e88111a7c7c3a6e50c3d0c | 5e131aa10b7f4cd0e3f8eedb8f8fe592192f05afd6096f6545dee27c344c299d |
| cpp/search/searchnode.h | cedbae37d40246585a35a83a08fe47d6185fee25 | aba691088ea8f5fc75aa7c90b6d1149d6dab2345d2bc87ebeb22a7634f7c30fc |

The compiled component extracts the original **searchresults L197–243**
complete LCB branch and **searchhelpers L566–617** helper (including zero-visit
fallback), rather than approximating them. The unchanged native
`NodeStatsAtomic::getChildWeight` / `getChildWeightSq` implementation (header
L64–90) is provided by the existing checked native stats bridge. The caller
must preserve the allocated child order and supply the play-selection values
**after root reduction L141–195** and the `nonLCBBestChildWeight` determined
**before reduction L116–139** (the original stability-adjusted goodness).
The latter is not the parent's visit count, parent total weight, or FPU
parentWeightPerVisit. LCB uses no parent-weight statistic. It is an intermediate
selection adjustment, before later direct-policy fallback, pruning/subtraction,
scaling, move sampling and policy-target writing.

The original `Play::extractPolicyTarget` (cpp/program/play.cpp L917–948)
calls getPlaySelectionValues; use of LCB in that function affects actual target
values, not only selection of a played move. The caller must preserve raw
marginal visit counts separately from adjusted floating selection weights.

## Exact calculation and restrictions

For a child with actual childVisits and edgeVisits:
- share = edgeVisits / max(childVisits, 1);
- W = raw weightSum × share, Q = raw weightSqSum × share²;
- no child visits or W<=0 or Q<=0: radius=2×utilityRangeRadius×lcbStdevs and
  LCB=−radius;
- ESS=W²/Q, priorWeight=W/ESS³; floor utilitySqAvg to utilityAvg²+1e−8;
- update the second moment with the prior adding range-radius² to the prior
  variance, then W'=W+priorWeight, Q'=Q+priorWeight²;
- ESS'=W'²/Q', radius=lcbStdevs×sqrt((adjustedSq−utilityAvg²)/ESS');
- selfUtility is the mean plus score-ending correction from the acting player
  perspective, and LCB=selfUtility−radius.
- consider only weight>0 and weight>=minVisitPropForLCB×pre-reduction best
  weight. Choose strict largest LCB in preserved child order. For non-buggy
  mode, index zero is eligible; historical buggy mode requires index>0.
  When a different child has larger LCB but insufficient eligibility, skip its
  adjustment contribution. For nonnegative excessValue, original factor
  (radius+excess)/(radius+.20×excess) is squared and multiplied by that child's
  already-reduced weight; the best eligible weight is raised to the maximum.
  No other child weight changes.

The upstream first helper signs canonical White utility by parent.nextPla.
Current Tank marginal stats are already per-seat self utility. The adapter
therefore supplies self-values and the native White branch for **both seats**;
it does not re-negate seat 1. Tests also exercise the original canonical
White/Black sign branches explicitly.

Go-specific getEndingWhiteScoreBonus (searchhelpers L370–442) applies only
at root, using a board/ownership map, area/territory scoring, ko, captures,
connected groups, pass/button. getScoreUtilityDiff (L283–295) additionally
requires Go score mean/stdev, board area and recentScoreCenter. These have no
equivalent configured in the virtual 2P scalar outcome task. The native
adapter has explicit zero hooks, permitted **only** for unit win/loss utility,
staticScoreUtilityFactor=dynamicScoreUtilityFactor=rootEndingBonusPoints=0.
No four-/six-player use, hidden Go score/ownership, or fabricated visit
moments are supported. Invalid or missing weighted data, inconsistent edge
counts, and unsupported config fail closed. The underlying original helper
is mathematically defined more broadly than this verified adapter.

Example training configurations explicitly enable LCB:
- selfplay8mainb18.cfg L144–146,L173: true,5.0,.15,nonbuggy=true
  (SHA-256 fe83edefccf869826e2f0019c259a707421824c3f76fd8cab4e998dc342124c0).
  That Go configuration has winLoss=1, staticScore=.05, dynamicScore=.30,
  rootEndingBonusPoints=.5, hence utilityRangeRadius=1.35, not our 1.
- selfplay2.cfg L133–135,L164: same LCB parameters; dynamicScore=.40,
  staticScore=0, ending bonus=.5, radius=1.40
  (SHA-256 affbb19d81aeffdc8c1acc13cb04d9a867c32c73eac3d5f62fb3a255838ab239).
- Setup default enables LCB if absent (cpp/program/setup.cpp L760–762),
  distinct from the raw SearchParams constructor false.

The adapter's default is **disabled**. No claim that the full Go training
configuration or the Tank experimental pipeline currently enables it.

## Integration API

```python
from katatank.play_selection_lcb import build, ChildStats, Config, apply_lcb
dll = build(tmp)
children = []
for action in allocated_children_in_original_order:
    actual_edge_visits = edge_counts[action]
    snapshot = marginal_arms[action].snapshot(seat, actual_edge_visits)
    children.append(ChildStats.from_snapshot(snapshot, actual_edge_visits))
result = apply_lcb(
    dll, reduced_weights, children, pre_reduction_best_child_weight,
    Config(enabled=True, stdevs=5.0, min_visit_prop=.15, use_non_buggy=True),
    player_count=2, seat=seat, stats_perspective="seat-self")
# result.weights feeds the caller's still-required prune/scale/target pathway.
# result.lcb/radii are diagnostics. result.computed distinguishes flags.
```

Use `snapshot(seat, actual_edge_visits)`, not `snapshot(seat,0)` when the
actual edge is visited. Source integration must prove true weighted sample
stats; the adapter cannot authenticate a fabricated dictionary, but does not
invent moments or substitute visit counts. Concurrency concerns are outside
this single stable-snapshot boundary.

`python -m unittest -v katatank.test_play_selection_lcb`: exact native-source
branch against independent arithmetic using actual unequal-weight original
native-stat accumulator fixtures. Covers index-zero compatibility, minimum
eligibility, graph edge-weight scaling, zero-visit fallback, never/always
flags, White/Black native sign and both self-seat semantics, unsupported
config/invalid/missing moments. Synthetic tests only, no games or training.
