# Experiments

One entry per training run that informs a decision: config, commit, what changed, the result
(from `cambio eval` on shared seeds, every table size), and what it means. Newest first.

## 2026-12-24 · base-trial: does the pipeline learn?

- **Config:** `configs/train/base.yml` (perfect memory, n = 2..6, net d=64 x 2 layers, 384 games
  per iteration, PPO 2 epochs, league from iteration 10), 80 iterations, ~6 minutes on an M1 Pro
  (rollouts ~15k decisions/s on 6 workers; the PPO update on MPS is ~75% of wall time).
- **Learning curve** (relative win rate vs the heuristic, 120 games per size, during training):
  0.27 (it 10) -> 0.45 (30) -> 0.69 (50) -> 1.08 (70) -> 1.17 (80), still rising.
- **Final, 600 games per size vs a heuristic field:**

  | n | win% | relative | its score | heuristic score |
  |---|------|----------|-----------|-----------------|
  | 2 | 48.1 | 0.96 | 7.9 | 6.2 |
  | 3 | 40.1 | 1.20 | 8.6 | 7.8 |
  | 4 | 33.4 | 1.33 | 8.4 | 8.3 |
  | 5 | 29.4 | 1.47 | 9.4 | 8.7 |
  | 6 | 27.8 | 1.67 | 9.0 | 8.8 |
  | mean | | **1.33** | | |

- **Reading:** the pipeline learns, and fast. After 6 minutes the model beats the heuristic at
  3-6 players and is at parity heads-up. It wins more *while scoring worse on average*: it has
  learned that the goal is to be lowest when the game ends (when to call), not to minimise its
  hand. Heads-up is its weakest size: the first thing to watch in longer runs.
- **Next:** the full 500-iteration run; then the rating ladder (ROADMAP 1.2) so progress is
  measured against more than one fixed opponent.
