# Experiments

One entry per training run that informs a decision: config, commit, what changed, the result
(from `cambio eval` on shared seeds, every table size), and what it means. Newest first.

## 2026-12-24 · the rating ladder, first reading (base)

- **What:** `cambio ladder runs/base` (ROADMAP 1.2) with the gauntlet in `configs/ladder.yml`:
  random, the heuristic (anchor, 1000), the heuristic calling at <= 4 and at <= 9, and
  milestones base@100, base@200, base@500. Gauntlet calibrated on 3,000 games per table size;
  each checkpoint rated on 1,000 games per size against it. ~7 minutes.
- **Gauntlet** (Elo scale, per table size):

  | player | n=2 | n=3 | n=4 | n=5 | n=6 | mean |
  |---|---|---|---|---|---|---|
  | random | 607 | 553 | 569 | 558 | 546 | 567 ± 15 |
  | heuristic | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 |
  | heuristic, call <= 4 | 1011 | 1001 | 1020 | 1017 | 1018 | 1014 ± 7 |
  | heuristic, call <= 9 | 988 | 1003 | 996 | 994 | 969 | 990 ± 7 |
  | base@100 | 992 | 1060 | 1088 | 1114 | 1118 | 1074 ± 6 |
  | base@200 | 1125 | 1161 | 1182 | 1211 | 1188 | 1173 ± 6 |
  | base@500 | 1124 | 1175 | 1205 | 1243 | 1231 | 1196 ± 6 |

- **base checkpoints:** 50: 905, 100: 1076, 150: 1160, 200: 1181, 250: 1187, 300: 1189,
  350: 1198, 400: 1195, 450: 1194, **500: 1206** (± 5 each; per size in `runs/base/ladder.json`).
  base@500 rated as a candidate (1206) agrees with base-500 calibrated inside the gauntlet (1196)
  within two standard errors, as it should.
- **Reading:**
  - Same story as the arena: most of the gain by iteration 150, then +45 points over the last
    350 iterations. No regression: the last checkpoint is the best.
  - 200 points over the heuristic means about 3:1 odds heads-up. The arena's 2.26x relative win
    rate against a field of heuristics translates to somewhat more (n = 6: a 49.8% share against
    five heuristics is ~280 points); the Luce model assumes strength is the same whoever else is
    at the table, and the model gains more against a table of heuristics than against a mixed
    one. Use the ladder to rank checkpoints and the arena for head-to-head questions.
  - The heuristic's call threshold barely matters (call <= 4 is +14, call <= 9 is -10): its
    weakness is elsewhere, which is what ROADMAP 1.3 is for.

## 2026-12-24 · base: the first full run, to convergence

- **Commit:** `1d3ef8f` (run started right after it). **Rules:** `standard`, deck-only draws.
- **Config:** `configs/train/base.yml` unchanged (perfect memory, n = 2..6, d=64 x 2 layers,
  384 games/iteration, PPO 2 epochs, league from iteration 10), all 500 iterations: 8.8M
  decisions in ~45 minutes on an M1 Pro, of which rollouts 11 min and the PPO update 32 min
  (the update is the bottleneck, not simulation: noted for ROADMAP phase 2).
- **Learning curve** (`cambio plot runs/base`; in-training evals are 120 games per size, so
  each point is noisy by about ±0.1):

  ![base learning curves](img/base-curves.png)

  Parity with the heuristic at iteration ~70, mean 2.0 by ~130, then a plateau: every
  evaluation from 190 to 500 lies between 2.1 and 2.35 (one dip to 1.84 at 380), while entropy
  keeps falling slowly (0.30 -> 0.21). It has converged *for this network and these
  hyperparameters*; more iterations will not buy much.
- **Checkpoints on shared seeds, 2,000 games per size vs a heuristic field** (relative win
  rate; ± one standard error: 0.02 at n = 2 up to 0.07 at n = 6):

  | checkpoint | n=2 | n=3 | n=4 | n=5 | n=6 | mean |
  |------------|-----|-----|-----|-----|-----|------|
  | 100 | 1.04 | 1.37 | 1.58 | 1.88 | 1.93 | 1.56 |
  | 200 | 1.37 | 1.76 | 2.06 | 2.49 | 2.64 | 2.07 |
  | 260 | 1.44 | 1.89 | 2.14 | 2.47 | 2.81 | 2.15 |
  | 300 | 1.42 | 1.85 | 2.21 | 2.56 | 2.79 | 2.17 |
  | 400 | 1.37 | 1.87 | 2.35 | 2.73 | 3.00 | 2.26 |
  | 440 | 1.36 | 1.80 | 2.19 | 2.59 | 2.83 | 2.15 |
  | **500** | 1.38 | 1.91 | 2.34 | 2.68 | 2.99 | **2.26** |

- **Final model (500) in detail:**

  | n | vs heuristic: win% | relative | its score | heuristic score | vs random: relative |
  |---|------|------|-----|------|------|
  | 2 | 69.1 | 1.38 | 6.5 | 9.9 | 1.86 |
  | 3 | 63.7 | 1.91 | 5.3 | 10.1 | 2.70 |
  | 4 | 58.4 | 2.34 | 4.8 | 9.9 | 3.52 |
  | 5 | 53.5 | 2.68 | 4.9 | 10.1 | 4.33 |
  | 6 | 49.8 | 2.99 | 4.9 | 10.3 | 5.08 |
  | mean | | **2.26** | | | **3.50** |

  For scale, the heuristic against random on the same seeds: 1.85 / 2.57 / 3.31 / 4.09 / 4.74,
  mean 3.31. So the model beats random by more than the heuristic does, at every size.
- **Reading:**
  - The model now *also* scores lower than the heuristic (about 5 vs 10), unlike base-trial at
    80 iterations, which won by timing its call while holding worse hands. It has learned to
    build low hands, not only when to call.
  - At six players it wins half its games against five heuristics. Heads-up is the weakest
    size (69% of games) and gained least after iteration 200 (1.37 -> 1.38): the first target
    for table-size balance (ROADMAP 3.2).
  - **Game-length spikes** (top right: 40 -> 70-80 decisions around iterations 75, 315 and
    480) are episodes where self-play drifts toward not calling Cambio: at checkpoint 480,
    1-6% of self-play games end on the turn cap with no call and players average 10-13 turns
    (vs 4.5-6 at checkpoints 300 and 500, where every game has a call). Each recovers within
    ~20 iterations, and the value loss rises with them. Self-play alone can wander; the ladder
    (1.2) will show whether these episodes cost strength against fixed opponents.
  - The value loss drifts up after iteration ~90 even as play improves; likely because games
    between sharper players are closer and harder to predict, not checked yet.
- **Next:** the rating ladder (ROADMAP 1.2), so checkpoints are ranked against each other and
  not only against one fixed heuristic; then a stronger heuristic (1.3), since the current one
  is now beaten 2.26x.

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
