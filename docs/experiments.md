# Experiments

One entry per training run that informs a decision: config, commit, what changed, the result
(from `cambio eval` on shared seeds, every table size), and what it means. Newest first.

## 2026-12-24 · base-trial: does the pipeline learn?

- **Rules:** `standard`, deck-only draws (taking the top discard is not allowed).
- **Config:** `configs/train/base.yml` (perfect memory, n = 2..6, net d=64 x 2 layers, 384 games
  per iteration, PPO 2 epochs, league from iteration 10), 80 iterations, ~6 minutes on an M1 Pro
  (rollouts ~15k decisions/s on 6 workers; the PPO update on MPS is most of the wall time).
- **Learning curve** (relative win rate vs the heuristic, 120 games per size, during training):
  0.30 (it 10) -> 0.47 (30) -> 0.67 (50) -> 1.04 (70) -> 1.10 (80), still rising.
- **Final, 600 games per size vs a heuristic field:**

  | n | win% | relative | its score | heuristic score |
  |---|------|----------|-----------|-----------------|
  | 2 | 38.6 | 0.77 | 9.5 | 5.9 |
  | 3 | 32.9 | 0.99 | 9.7 | 7.8 |
  | 4 | 30.7 | 1.23 | 10.7 | 8.9 |
  | 5 | 24.7 | 1.24 | 10.7 | 9.2 |
  | 6 | 21.0 | 1.26 | 11.7 | 9.5 |
  | mean | | **1.10** | | |

- **Reading:** the pipeline learns, and fast: after 6 minutes the model beats the heuristic at
  4-6 players, is level at 3 and behind heads-up. It wins more than its share *while scoring
  worse on average*: it has learned that the goal is to be lowest when the game ends (when to
  call), not to minimise its hand. Heads-up is its weakest size: the first thing to watch in
  longer runs. (An earlier run with discard draws allowed reached 1.33; the rule was wrong and
  has been removed from the house ruleset.)
- **Next:** the full 500-iteration run; then the rating ladder (ROADMAP 1.2) so progress is
  measured against more than one fixed opponent.
