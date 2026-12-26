# Independent audit and continuity contract
Controller: wanyuan1369/KataGofork audit-control, immutable commit e825793dda92a292c5a13df0d9f201d1aececea6.
Every port push/PR runs both existing audit/tests and a separately defined reusable verifier pinned to the controller commit. It retrieves live official master, pristine fork, and the exact candidate Git commit. It checks the complete Git object inventory, original source files, allowed scope, frozen test/referee objects, manifest and progress status. It does not import candidate audit.py or trust the candidate's self-reported file list. The controller also runs on its own branch push, comparing the live candidate.
The current approved scope is stage 2 only: no original upstream files edited, no search/network/training/strength completion claims. New paths and edits to upstream require a deliberate independent controller update; do not alter the regression tests to pass.
Progress.json is the durable handoff record. Read it and run preflight before future changes. The 29-opponent archive remains local; do not confuse opponent smoke results with KataTank strength.
Limitations: same owner/account has write access to both branches. True independent governance requires owner-controlled branch rules and preferably an independently administered repository or reviewer. No branch protection, external reviewer, per-second monitor or periodic GitHub schedule is claimed. GitHub schedules use the default branch, which must remain an untouched KataGo mirror. Existing checks validate source and local tests, not full algorithm equivalence or server parity.

Controller v2 additionally creates five synthetic bad commits locally and requires rejection for original source tampering, weakened frozen tests, missing and unregistered files, and a false training completion claim. No synthetic commit is pushed. The PUCT component scope is approved; full search remains pending.

Controller v3 expands only the FPU component and agent instructions, freezing the new FPU test and instructions. Review-only PR #1 targets review-baseline, not master. A GitHub Copilot reviewer request was attempted, but the subsequent API read showed no requested reviewer or review. Do not mark Copilot active without actual review evidence. The repository instructions and owner review remain separate from executable checks.

Controller v4 permits only the original statistics bridge scope and freezes its new regression test. Source slices are verified by exact Git blob and line boundaries; no original algorithm edits. PR #1 still has no confirmed Copilot review as of this checkpoint. Dedicated Copilot code-review API exists but is not exposed by the current connector. Independent automated review and owner branch protection remain necessary.

Controller v5 permits the graph-table bridge and freezes its regression test. A separate UBSan diagnostic compiles the native graph bridge and original table/lock/SHA sources with undefined behavior instrumentation. This is a component-level runtime diagnostic, not whole-program safety proof. PR #1 still has no confirmed Copilot review.

Controller v6 permits only the joint transition and original edge catch-up bridge; freezes the corresponding test. Previous graph and UBSan checks passed. No Copilot review exists yet. No original source edited.

Controller v7 permits the exact original child scoring bridge and freezes its regression tests. Previous joint transitions and catch-up passed CI 51897620993. Go-only pass/anti-mirror and hint hooks are not used by the isolated bridge; full search still pending. PR #1 has no confirmed Copilot review.

Controller v8 permits the exact original child reweighting and aggregate component and freezes its regression tests. Previous child scoring passed CI 51898031730. Direct NN utility and weights are inputs, not yet computed by a tank NN. No full backup or search claim. PR #1 has no confirmed Copilot review.

Controller v9 allows the original complete node recomputation boundary and freezes its regression tests. Previous aggregate CI 51898440171 passed all checks (9 vendor, 45 port, 3 UBSan, 5 mutations). New recomputation tests pending. No confirmed Copilot review on PR #1.

Controller v10 permits the bounded recursive native path harness and freezes its tests. Previous full recompute CI 51898989333 passed 9 referee,49 port,3 UBSan,5 mutations. New orchestration is explicitly not the original complete search or a simultaneous multiplayer policy. No confirmed Copilot review.
Controller v11 permits only the game-specific neural I/O prototype and freezes its dedicated smoke test. Previous bounded recursive path CI 51899728285 passed 9 referee,52 port,3 UBSan,5 mutations. New CPU PyTorch job must pass before claiming neural I/O verified. The original Go trainer, targets and export are not connected; no confirmed Copilot review.

Controller v12 permits native trajectory collection and freezes its smoke tests. CI 51900258848 passed all 71 checks. Network priors must not be represented as search visits. Terminal points and pairwise outcomes originate from supplied referee. The one-step value gradient is not the full original trainer. No confirmed Copilot review.
