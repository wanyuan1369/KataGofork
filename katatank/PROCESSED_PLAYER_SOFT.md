Original source boundary (pinned files in processed_player_soft.py):
* cpp/program/play.cpp 917–953: processed player policy target.
* trainingwrite.cpp 348–355, 551–569, 1185–1187: channels 0 current
  processed policy, 1 next-turn opponent policy, separately weighted.
* Metrics 596–605,661–692: heads 0/2 share channel 0, soft head uses
  quarter power of normalized int16 + epsilon, legal mask. Train default 8.
* Metrics heads 1/3 rely on independent next-turn target, not same-state
  simultaneous opponent edges; no such exact mapping claimed.
* Heads 4/5 consume channel0 but original optimistic weighting relies on real
  score/ownership, long/short value outcomes, and error targets. Remain rejected.
* cpp/program/play.cpp 966–995, trainingwrite.cpp 398–406: Q independent
  child samples (real visits capped at 32000 in upstream storage); Metrics
  Q loss uses sqrt(real visits). Existing tank Q keeps real marginal visits
  (local budgets <=10000), WL-only; no claim of full Q quantization/score.
Use TrainerStep(...,processed_player_soft=True) only with verified v2
processed datasets. Default false; auxiliary/trajectory/optimistic combination
rejected. Checkpoints carry explicit flag; old checkpoints default false.
Original soft coefficients and loss method retained; no extra labels invented.
