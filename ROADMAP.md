# Roadmap

The goal: the strongest Cambio players we can train, at 4-player tables for now (2026-12-25: one
table size keeps what the network must learn simple; 2-6 later) and under different memory limits, and then an understanding of *how* they play. Ship one item per PR, in
order within a phase; record each experiment's config, commit and result in
`docs/experiments.md`. Strength is always the **relative win rate** from `cambio eval`: win share
x table size (1.0 = parity), at 4 players (before 2026-12-25: averaged over n = 2..6).

## Phase 0: foundations (done)

- [x] Rules in one place (`cambio/game/rules.py` + `presets/`), every ambiguity a knob (docs/rules.md)
- [x] Reference engine: every decision a step, seeded and replayable, exact per-player memory with per-seat caps and a FORGET decision
- [x] Engine tests: invariants under random play across variants and caps, plus one test per rule
- [x] Observation encoder with a no-leak test; feed-forward transformer net with pointer heads over card positions and a per-seat win-share value head
- [x] Baselines (random, heuristic), batched multi-game runner, arena by table size
- [x] PPO self-play with worker processes and a league of past snapshots; CLI: `bench`, `play`, `eval`, `train`
- [x] Sample games: training saves one self-play game at each of 10 evenly spaced generations (seed + actions + the model's probabilities and win estimates); `cambio sample` makes them from checkpoints; `cambio review` steps through them turn by turn in the terminal, showing every hand, what each player knows, and what the model weighed

## Phase 1: a measured baseline

1. [x] **First real run.** `configs/train/base.yml` to convergence; write the learning curve and final per-table-size results to `docs/experiments.md`. Plot script for `metrics.jsonl` (`cambio plot`). Converged at 2.26 vs the heuristic by iteration ~200-500 (PR #3).
2. [x] **Rating ladder.** A fixed gauntlet (random, heuristic variants, frozen milestone checkpoints) and a multiplayer rating for every checkpoint, by table size: `cambio ladder`. Catches "beats the heuristic but lost to last week's model". Plackett-Luce "who wins" on the Elo scale, gauntlet held fixed (PR #4).
3. [x] **Stronger heuristics.** A careful hand-written player (card counting, opponent tracking, a call threshold that depends on table size). A learned agent that can't beat a good heuristic is a bug, not a result. `careful`: 2.39x the heuristic; level with base@500 on the ladder, behind it head-to-head (PR #5).
4. [x] **Run metadata.** Every run and checkpoint stamped with git SHA, rules hash and config, so results stay comparable as code changes. `cambio/stamp.py`, `runs/<name>/run.json`, `cambio info` (PR #6).

## Phase 2: training throughput

Measure first, then speed up the slowest part. The profile (2.1, docs/experiments.md) puts an
iteration at base@500 at 74% PPO update (4.5 s on MPS), 20% rollouts (1.2 s, of which 85% is
the network's forward pass in the workers and ~11% the engine, views and encoding), 6%
in-training evaluation. So the order is: the update, then hiding the rollouts behind it, then
the evaluation; simulation waits until inference is much cheaper.

1. [x] **Profile** a training iteration: rollouts (engine steps, `View` + encoding, inference), the
   PPO update (per minibatch, MPS vs CPU), and the in-training evaluation. `cambio profile`;
   `metrics.jsonl` records `eval_s` and `iter_s` (PR #10).
2. [x] **Faster PPO update.** Measured: the cost is per sample, not per kernel (MPS minibatch time
   is proportional to its size; MPS 2x CPU; 16,384 collapses on MPS), and backward is 70-80%.
   Half precision and `torch.compile` gave nothing; fewer tokens did: the network attends only
   to card positions, packed (13 of 48 on average). Update 1.9x and rollouts 2.1x faster per
   decision, a whole run 23 min instead of ~45, same strength (ladder 1215 vs 1212) (PR #11).
3. [x] **Actor/learner overlap.** The workers play the next batch while the learner updates
   (one update of policy lag). Plain PPO drifted under the lag (KL 3x, 1.12 vs 1.15 against
   careful); decoupled PPO (trust region from the update's starting weights, truncated
   importance weight) fixed it: 16% faster per decision, ladder 1209 vs 1215, within noise
   (PR #12). Inference is compute-bound from batch 8 up, so larger batches do not help.
4. [x] **Cheaper in-training evaluation.** It runs in the worker pool, one task per table
   size, queued behind the next rollouts, so it plays while the learner updates: an iteration
   with an evaluation went from 3.6 s to 2.3 s, the same as one without (PR #13).
Deferred (2026-12-24): with the overlap (2.3) the rollouts are hidden behind the update (the
learner waits ~2 µs per decision on them), so a faster simulation saves no training time now.
Take these up when rollouts are the bottleneck again, e.g. with decision-time search (3.6).

5. *(deferred)* **Encode from engine state** straight into numpy buffers (skip the `View`
   object), proven identical to the `View` encoder by a test.
6. *(deferred)* **Native engine.** Port the engine to Rust (PyO3) or Numba behind the same
   interface; a differential test plays both on the same seeds and actions and fails on any
   difference. The Python engine stays the readable reference. Target 10-50x.

Note: a full-screen app in the foreground slowed rollouts 15x (macOS moves background work to
the efficiency cores); train with the machine otherwise idle, or measure under the same load.

**Speed at scale** (the user's request, 2026-12-26; measured after the 3.7 sweep): at 256x4 the
PPO update is ~99% of an iteration (41 s), and 2.2's no-gain findings were made at 64x2, which
was overhead-bound. Measure again at scale, then:

7. [x] **Profile at scale.** `cambio profile` also gives the share of the trunk's tokens that
   are padding and one encoder layer timed in parts (attention block, attention core,
   feed-forward), and `--variants` times the update under other learner options. At 256x4:
   30% of the trunk's tokens are padding; backward is 78% of the update.
8. [x] **Fused attention.** Training already calls `scaled_dot_product_attention`; at 256x4 the
   attention core is 11% of a layer (the rest of the attention block is its projections,
   the same matrix products as the feed-forward). A custom kernel could save part of 11%: not
   built.
9. [x] **`torch.compile`** of the learner's trunk (`compile`): 30-40% *slower* on MPS at every
   size (256x4: 42.5 s vs 32.6 s an update). Off.
10. [x] **Half precision** in the update (`precision`: fp16 with a loss scaler, bf16): fp16
   0-3% faster, bf16 slower (the M1 has no bf16 arithmetic). Off: not worth the numerical risk.
   Both options stay for other hardware (a CUDA GPU is where they usually pay).
11. [x] **Smaller trunk batches** (`trunk_rows`, default 1,024): the learner's trunk runs on
   groups of at most 1,024 rows, sorted by length, the same function. Not in the original
   request: built for the padding 2.7 found, but the gain is that MPS spends far more per row
   on one 4,096-row batch than on four of 1,024 (the padding costs little). Update 1.4x / 1.5x
   / 2.0x faster at 64x2 / 128x3 / 256x4; a whole 128x3 iteration 1.54x in training. At 64x2
   the rollouts (2.1 s) now nearly match the update (2.9 s): 2.5-2.6 come back into view.

**Scaling out** *(deferred, 2026-12-26: the user's call to keep everything local for now; and
not Databricks: its free tiers have little or no GPU, and its strengths are data pipelines. If
revisited: one rented GPU machine with many CPU cores (Lambda, or RunPod with 16+ vCPUs) for 12-13,
Modal for 15-16.)* Originally: Databricks (the user's request, 2026-12-26): one M1 Pro caps what we can try
(a 64x2 run ~35-50 min, 3.17's bigger batches ~2-3 h, every eval on 6 cores). Port the same
code, not a rewrite: the engine, the network and the configs stay as they are, the local path
keeps working, and a seed gives the same games on either. The user sets up the workspace and
its credentials; nothing in the repo holds them.

12. **Measure first.** Where the time would go on a cluster: a profile (`cambio profile`) of the
    1v1 64x2 and a larger net on one CUDA GPU node and on a CPU-only node, against the M1.
    Prices per run (DBUs plus instances) next to the minutes saved, so each step below is
    taken for a number, not by default.
13. **Train as is on one GPU node.** The repo as a Git folder, installed with its extras; runs
    and checkpoints to a Unity Catalog volume. `device: auto` already picks CUDA. Then try
    what MPS refused (2.9-2.10): `compile` and `precision: bf16` usually pay on CUDA, and
    `trunk_rows` may want a different value there.
14. **Rollouts across many CPUs.** Rollout workers are a local `ProcessPoolExecutor`; put them
    on Ray on Databricks (actors on the cluster's workers, weights broadcast each iteration),
    behind the same interface, so more games per iteration (3.17) cost wall time only up to
    the learner's. The actor/learner overlap stays.
15. **Evals in parallel.** `eval`, `duplicate`, `ladder` and `keep` are many independent games
    with fixed seeds: split by seed across the cluster (Ray or Spark) and merge, the same
    numbers as one process (a test holds it). A 4,000-game eval or a full ladder in seconds.
16. **Runs as jobs, results tracked.** Sweeps (`scripts/sweep.sh`) as Databricks Jobs, one task
    per config; metrics, the run stamp and checkpoints logged to MLflow alongside
    `metrics.jsonl`, so runs compare in one place.

## Phase 3: learning quality

1. [x] **PPO tuning**, judged on the ladder and the careful field: entropy and learning-rate
   schedules, batch size, GAE λ, network size, run length; one change per run, a second seed
   for gains near the spread (~0.06 careful, ~7 ladder). Only 768 games per iteration held on
   both seeds (careful 1.16/1.17, ladder 1218/1217 vs base 1197): base.yml now uses it
   (double the cost; 1,000 iterations at the same cost gained nothing). d128x3 gained about
   as much at double cost, not yet stacked; entropy decay did not repeat (PR #15).
2. [x] **Table-size balance.** Sample table sizes by how far each is from its best (a curriculum), so no
   size is neglected; report the worst size, not only the mean. `size_curriculum` (off by
   default): no gain on two seeds; heads-up stays the worst size with up to 1.5x its share
   of games. Every evaluation reports its worst size (PR #16).
3. [x] **League.** Prioritized fictitious self-play (opponents sampled by how often they beat the
   learner) and exploiter agents trained only to beat the current main agent, to keep the main
   agent robust. `pfsp` and `exploiter_frac` (off by default): neither was stronger on two seeds
   (careful 1.11-1.13, ladder 1205-1208); robustness is measured in 3.4 (PR #17).
4. [x] **Exploitability proxy.** Train a fresh best-response agent against a frozen model; how much it
   wins is how exploitable the model is. `cambio exploit`; the best response starts from the
   target's weights, since a fresh one stays below parity (0.80 vs careful). At 500 iterations no
   network is measurably exploitable (0.99-1.04); against careful it gains 1.13 to 1.17 (PR #18).
5. [x] **Reward variants.** Win share (now) vs score margin vs rank; check which makes the strongest
   *winner*. Margin (softmax of -score / 5): ladder 1238 and 1233 vs 1219 and 1219 at 768 games, and
   the best against the heuristic (2.45); rank no better than win. base.yml uses margin (PR #19).
6. [x] **Decision-time search.** Determinized rollouts or information-set MCTS using the value head, for
   the calls that matter most (Cambio calls, king swaps). Measure strength gained per unit of
   compute. `search:ckpt=…`: kings only, 8 worlds, 4 decisions ahead, value from the searcher's
   own view: +0.02 to +0.04 vs careful on four win-reward models for 2.4x the play time; +0.007
   on the margin base. Searching Cambio calls lowered strength; off by default (PR #20).
7. [x] **Scaling sweep.** The base as of 2026-12-25 (margin reward, 768 games per iteration,
   belief heads and move history on, 4 players; `configs/train/sweep/`): d_model x layers 64x2
   (500 iterations; also the 4-player reference), 128x3 (750) and 256x4 (1,000), since a bigger
   net needs more data before it plateaus (~0.5, 2 and 9 hours). Scored against careful (4,000
   games), on the ladder and the keep check at 4 players, and on the belief accuracy; a second
   seed where a gain is near the spread. If strength keeps rising with size, scale up; if it
   flattens, capacity is not the limit. The bet (the user's, 2026-12-25): the beliefs and the
   history pay off once the net has room to use them. `make sweep` runs it all (resumable;
   `make sweep-status`, `make sweep-stop`).
   Seed 0 (2026-12-26): careful 1.18 / 1.26 / 1.24, ladder 1231 / 1248 / 1236; belief accuracy
   15.6% / 16.7% / 17.5%. Strength flattens after 128x3, the beliefs keep improving.
   Second sweep (the user's call, 2026-12-26), in place of the 4-player second seeds: 1v1 only
   and 6 turns of move history (`history: 6`; was 3), now the base. 64x2 against 128x4, each on
   seeds 0 and 1, 750 iterations each (`configs/train/sweep-1v1/`, `make sweep`): scored against
   careful, on the ladder and the keep check at 2 players. Result: no size effect at 1v1
   (careful 1.08 vs 1.03, ladder 1172 vs 1160, means of two seeds; the 64x2 seeds alone differ by
   0.13), and no gain over the earlier mixed-size 3-turn nets at 2 players (1.05-1.10).
   Capacity is not the limit at these sizes.
8. [x] **King-decision diagnostic.** The network swaps at ~99-100% of king decisions, even for a
   higher card, though it has seen both cards since PR #7. Find where the information is lost:
   the swap rate by card difference; linear probes for "the looked-at card is lower" on the
   trunk, layer by layer (the input embedding as a control); and the value head's own
   comparison of swap vs keep. Then fix it where it breaks (policy, value or representation).
   `cambio kings`: the card tokens hold "lower" at 92-97%, the global token at 69-88%. A pointer
   head reading the cards (`king_pointer`) learned the swap on one seed and not the other, no
   strength gain: the information is there, the signal to use it is weak (worth ~0.01). Off by
   default (PR #25).
9. [x] **A rough ceiling.** A cheating player that sees every card (and a careful player given the same
   sight): how far above careful perfect information goes. That bounds the headroom left to
   a fair player in a game this lucky. `cheat:base=careful,call_max=99,call_lead=4` (sees every
   hand, not the deck): 1.48 vs careful; in the base's field careful 0.81, the base 1.00, the
   cheater 1.30, so the base has covered ~40% of careful-to-cheater (PR #22).
10. [x] **Belief heads.** Auxiliary targets from the true game: each hidden card's class (from its
    position token) and each seat's hand total (from the global token). Not rules: a dense,
    low-noise signal that makes the trunk build the beliefs a strong player needs (what is
    each opponent likely holding), which the policy can then use. Judged on the ladder and
    the careful field, two seeds, and on how well the beliefs themselves are predicted.
    Hidden cards guessed right 14-15% (from ~8%), but no gain in strength (careful 1.10-1.15 vs
    the base's 1.12-1.18 at 2-4 players). Off by default (`net.belief`).
11. [x] **Public move history.** What each seat did on its last few turns (drew from the deck or
    took the discard, kept the card or threw it, used a power, slammed, called), and how long
    each slot has held its card: the cues a human reads to guess who is about to call. Public
    information, so a memory cap does not apply to it (noted in docs/rules.md). An optional
    input (`net.history`): checkpoints without it keep loading. With it, also which seats have
    looked at each card. It improves the beliefs a little (15.4% vs 14.8% with them), not
    strength (1.15-1.16), and slows rollouts ~35%. Off by default.
12. [x] **Behaviour checks.** Does the network keep a card it could slam later? P(keep a known own
    card of rank r, when a replacement is on offer) by how many copies of r are still unseen,
    at the same card values. Run on the base, the belief net and the history net. `cambio keep`:
    every network lets a high card go more once its rank's copies are all played (+15-24 points;
    careful: none); about the same with or without belief or history. Training at 2-4 players
    only did not help at 2-4 (one PR for 3.10-3.12: shared code). Then (2026-12-25, the user's
    call): belief and history on in base.yml, to be used by the larger nets of 3.7, and
    training and evaluation at 4 players only.
13. **Held-out belief eval.** The belief acc in training logs is top-1 on the training minibatches,
    averaged over every epoch: it scores "probably low, unsure which" as wrong, and the samples
    are not held out. Measure the card head on fresh games instead: log-loss, top-1 against the
    most-common-class baseline, and calibration (when it says 30%, is it right ~30% of the
    time?), by game phase; and the totals head's error. Only positions the player does not
    know count, as in training. Run on the 3.7 nets, so the scaling write-up can say whether
    bigger nets hold better beliefs, not just better top-1 guesses.
14. **Distributional totals head.** The totals head is trained with squared error, so it learns
    only the expected total: a sure 14 and a coin flip between 4 and 24 look the same, and that
    difference is the whole of a Cambio call. Predict a distribution over each seat's total
    instead (binned, as the value head does with `shares`, or a mean and variance), judged with
    13's eval and on strength (careful, the ladder). Still a learned prediction of the true game,
    not a rule. Worth trying if 3.7 shows bigger nets making more use of the beliefs.

**Is Cambio too luck-dependent?** (the user's question, 2026-12-26, after 3.7 found no size
effect). Two readings, with different fixes: a low ceiling (little skill left to find above
careful), or a noisy signal (the skill is there, but each result is mostly luck, so PPO can
barely see what a decision is worth). 3.9's cheater (1.48 vs careful) shows information moves
results a lot, but not what a fair player can reach.

15. [x] **Duplicate deals.** Play every deal with the candidate in every seat (same hands, same
    deck order; seat 0 moves first): how often the same seat wins every rotation, against
    chance (`deal_kappa`: 0 the deal does not matter, 1 it decides), and a duplicate win rate
    whose error comes from the spread of per-deal means. `cambio duplicate`. At 1v1, the 1v1
    nets vs careful: kappa 0.04-0.06, so the deal decides little; the duplicate eval needs
    only ~1.2x fewer games, not worth switching to. The luck that is left is in the draws,
    which a duplicate cannot hold fixed: once play differs, who draws which deck card shifts.
16. **A fair ceiling.** A slow search at play time, from what the player knows only: sample the
    hidden cards consistent with its view (determinization), play each sample out many times
    with careful (or the net) for every seat, take the move with the best mean result. No
    training. If even that is ~1.1 vs careful, the fair ceiling is low (luck); at 1.3 or more,
    the skill is there and training is not reaching it. 3.6's search covered kings only.
17. [x] **Bigger batches: is noise the limit?** (the user's call, 2026-12-26, ahead of duplicate
    draws.) Train the 1v1 64x2 with 4x the games per iteration (3,072) and a 4x minibatch
    (16,384), so the number of optimizer steps is unchanged and each averages over four times
    the samples: half the gradient noise, the same lr (3e-4) and 750 iterations. Compared with
    the standard 64x2 (0.96 / 1.09 vs careful, two seeds). Clearly higher (well past 1.09):
    noise limits learning, and 18-19 are worth building; about the same: it does not. One seed
    first; a second if it lands near the seed spread. Result: faster and steadier learning
    (ahead of both 64x2 seeds until ~600), but the end within the seed spread: careful 1.12 vs
    1.09, ladder 1192 vs 1201; the value loss unchanged. Noise is a small part of the limit;
    4x the games is not worth it. 18-19 deprioritised; 20 next.
18. **Duplicate draws.** Hold the draws fixed too: each seat draws from its own stream of the
    shuffled deck (the k-th card a seat draws is the same in every rotation), so a duplicate
    pair differs only in decisions. How much of the luck the draws carry (kappa again); a
    variant of the game for measurement only (counting still sees one deck), checked against
    the real game's win rates.
19. **Training with less luck.** If 16 finds headroom and 17 says noise limits learning: score
    each decision against the same deal (and, with 18, the same draws) played with the seats swapped, so most of the luck
    cancels out of the advantage (a paired baseline; it pays only if 18 shows a pair shares
    much of the luck). Rather than keeping only pairs won twice (the user's first idea): that
    discards most decisions and teaches what worked when lucky.

**When the signal is the bottleneck** (the user's call, 2026-12-26). slam-open (everyone offered
every slam) showed it plainly: early blind slams cost penalties, the policy learned to pass
everywhere and never relearned slamming a card it knows (0.23 slams a game vs careful's 1.6;
0.13-0.23 vs careful), and the value head's loss sits near a coin flip (~0.67), so every
advantage is mostly noise. In order, after 3.17 says how much noise matters:

20. [x] **A privileged critic.** The value head is the baseline every advantage is measured
    against; it sees only what the player sees, so its guess is close to a coin flip. During
    training only, give it the true game too: every hidden card (`encode.truth`, already built
    for the belief heads) as extra inputs to a critic of its own, while the policy still acts
    on its own view (as in Suphx, OpenAI Five, AlphaStar). Nothing of it is used in play or
    evaluation. Judged by the value loss (how much the baseline explains) and by strength
    (careful, ladder) at the same iterations, on two seeds. Built: `critic: privileged`
    (the policy's shape, its own optimizer; the network's own value head still trains, so its
    loss stays comparable). Runs: `configs/train/critic/` (the 1v1 64x2, seeds 0 and 1, 750
    iterations), against the 1v1 sweep's 64x2 (0.96 / 1.09). Result: careful 1.06 / 1.08
    (mean 1.07 vs 1.03), ladder 1167 / 1167 vs 1135 / 1183: within the seed spread. The
    critic's loss is only a little lower (0.662 vs 0.671): with the hands known, the draws
    still decide; the baseline's view was not the bottleneck. Off by default; 21 next.
21. **Rare decisions.** The decisions that matter most can be a small share of all decisions
    (a slam on a known match among ~10 slam windows a game). Three fixes, each judged on
    slam-open (does it learn to slam what it knows, and to slam blind when it pays?) and on
    the standard game: (a) shaped rewards from the true game, potential-based so the best play
    is unchanged (Ng et al. 1999): each decision credited with the change in its seat's true
    hand total, never its card count (shedding a red king raises the total by 1; a joker
    changes nothing); (b) weighting decision types in the loss
    by how rare they are (per-phase weights), so ten passes do not drown one slam; (c)
    keeping exploration up where it collapses: a slower entropy decay or a per-phase entropy
    bonus. Still the network learning from the game, not a rule. A behaviour check for each
    fix (the user's edge case): slam your own known red king or joker only when an opponent
    knows it and would slam it (then give you a worse card); otherwise keep it. P(slam it) by
    whether an opponent has seen that card (the engine's seen-by marks), as `cambio keep` does
    for keeping. careful gets it half right: it never slams a red king, always a known joker,
    and ignores who has seen it. The yardstick, built first: `cambio slams` (per game: slam
    windows, slams of a card it knew, blind slams and how often right, missed matches; and the
    edge case, by whether an opponent knows the card, from its memory). slam-open-net64x2 @680:
    0.22 known slams, 0.95 missed, no blind slams; careful 1.58 known, 0.21 missed.
    (a) built: `shaping` (per point of the seat's true total; potential 0 at the end). With
    GAE it is the same as measuring advantages from V - shaping x total instead of V, so it
    helps only through lambda < 1: a decision that drops the total is credited at once (tests
    hold the invariance: at lambda 1 shaping adds a function of the state only). Runs:
    `configs/train/shaping/` (0.05, slam-open and standard, seed 0). Result: much weaker
    (standard 0.68 vs careful, ladder 978 vs 1135 / 1183; slam-open 0.47 vs 0.26, still no
    known slams): it learned to call Cambio at once (9 decisions a game vs 29). Under GAE the
    shaping is the baseline V - 0.05 x total, too low for every poor hand, so ending the game
    early looks good; a consistent baseline would cancel it. Off by default; rewarding the fall
    in total without the end term would change the objective (the user's call). The user's
    call (2026-12-26): try it, for the first half of a run only (`shaping_kind: fall`,
    `shaping_until: 0.5`), so slams are credited at once early and the real objective alone
    decides the end. Runs: `configs/train/shaping/*-fall-half.yml`. Result, standard: 1.09 vs
    careful (plain seeds 0.96 / 1.09), ladder 1178 (1135 / 1183), and it slams every known
    match (1.56 a game, 0.08 missed; careful 1.55 / 0.12, plain 0.54 / 0.11 missed). Behind
    while shaping is on, ahead once it is off. slam-open: 0.50 vs careful (plain 0.26), but still 0 known slams (1.50
    missed a game): the habit did not outlive the credit. The overnight push (the
    user's call, 2026-12-27): 128x4, 3,072 games an iteration, the privileged critic and
    first-half fall shaping, 1,000 iterations (`configs/train/big/net128x4-g3072-critic.yml`):
    1.14 vs careful, ladder 1194 (top; next 1183), 1.59 known slams and 0.09 missed a game. The
    strongest net yet, though one run cannot say which change earned it.
    (b) built, per the user (2026-12-26): a decision's kind is its phase, and a slam window
    where the player knows a match is a kind of its own (per phase alone would down-weight slam
    windows, ~a third of slam-open's decisions); `kind_weight` (the exponent on the kind's
    share, mean 1, cap `kind_weight_max` 10). Known-match windows are ~10% of slam-open's
    decisions, so at 0.5 they get ~1.8x a blind window's weight, while powers and kings get
    5-10x. Runs: `configs/train/kinds/` (0.5, both rules). Result: no change on the standard
    game (0.97, ladder 1125 vs 1135 / 1183); slam-open 0.41 vs 0.26 but still no known slams
    (1.67 missed a game): it wins with longer games, not by slamming. Off by default.

22. [x] **Play against them yourself** (the user's call, 2026-12-27): `cambio human`, one against one
    in the terminal, against any checkpoint or careful, to see what win rate a person reaches
    and so how much skill the game holds (beside 9 and 16's ceilings). A GUI only if the
    terminal cannot show it clearly.
    - **The table, each turn:** your cards (the ones you have seen, face up; the rest as `?`),
      the opponent's (the ones you have seen), the discard pile, the deck count, the move just
      made. Then your legal moves, numbered.
    - **Probabilities, toggled on and off while playing:** for each hidden card (yours and the
      opponent's) and for the deck's next card, the chance of each rank. From what you know:
      the unseen cards counted exactly. With the net's belief heads, its read too (it can use
      how the opponent has played), from your seat. Also the expected total of each hand.
    - **Slams, the user's rules:** after every discard you are asked whether to slam, and which
      card, every time, whether or not you know a match (so being asked gives nothing away).
      If you pass, the opponent may slam, your card included (then gives you one of its own).
      If you both slam, which goes first is random. Since 2026-12-27 that is the standard
      game (anyone may slam anyone's card, a random order) except that the computer players
      are asked only when they remember a match: the human seat alone is always asked
      (`snap_prompt: all` for that seat). The nets to play are the ones trained on the new
      standard; those trained before it played classic (`--rules classic` to play them on
      their own rules). The record shows the rules beside each score.
    - **The record:** each game saved (the deal, every move, the result) to `runs/human/`, and a
      running tally per opponent and rules: wins, average score margin, and the relative win
      rate vs careful with its interval. ~400 games give ±0.05; 50 games ±0.14.
    - **Built (2026-12-27), against careful first (the user's call):** `cambio human [--opponent
      SPEC] [--probs] [--games N]`. The probabilities are the exact count only: from what you
      know, every unseen card has the same distribution (one line covers yours, theirs and the
      next draw), and each hand's expected total; the slam prompt adds the chance an unseen card
      matches. The net's read (its belief heads, from your seat) is not built. You remember
      perfectly (the table shows every card you have seen), as the computer does. Your Elo is
      on the ladder's scale: the gauntlet calibrated at two players under the rules in play
      (careful 1124 under the new standard, 3,000 games, against 1153 under classic), you
      fitted against your opponent by `ladder.fit`.

23. [x] **How well can the cards be read?** (a side project, the user's call, 2026-12-28): a
    network trained only to predict each hidden card's class (15: rank, kings red and black
    apart) from what one player knows (counting, every seat's move history, who looked at
    which card), at 6 players, where the most is revealed. Supervised on every hidden card of
    every kept view, fresh games every iteration (no PPO). Scored in nats per hidden card
    against two yardsticks: the deck prior and exact card counting (the same distribution at
    every hidden position); the gap to counting is what behaviour gives away. `cambio predict
    train|eval|show` (`cambio/train/predict.py`, `configs/predict/base.yml`): 128x4, games by
    careful at every seat (my call: the 1v1 nets are off their training at 6 players, and
    their rules are classic), 2,000 iterations of 256 games. **Done (PR #65):** 2.292 nats a
    card vs counting 2.458 (0.24 bits; prior 2.696), 17.0% vs 14.6% accuracy; all of the gain on
    cards someone has looked at; it reads black-king swaps and passes (docs/experiments.md).

24. [x] **A table in the browser** (the user's call, 2026-12-28): `cambio table`, 2 to 6 players
    against careful (or any agent), each in a corner with a 2-column hand, the turns played out
    one decision at a time. With probabilities on, hovering a card you have not seen shows the
    card predictor's distribution (3.23; counting without one), hovering the deck the next
    card's: the unseen cards less what the predictor expects face down on the table. Known
    cards show their value. The 6-player predictor at smaller tables: still better than
    counting (2 players: 2.54 vs 2.61 nats), less well calibrated (0.04 vs 0.006). (PR #66)

25. [x] **Who is winning?** (the user's call, 2026-12-28): a win model that only predicts each
    player's chance of winning from what one player knows (its own and others' known cards,
    the discard counts, the move history) plus the card predictor's read of every card it does
    not know. Supervised on game outcomes, careful at 2 to 6 players (the table plays all of
    them), scored against chance (1/n) by table size and round; the same net without the card
    predictor's input says what that input adds (`configs/winprob/no-cards.yml`, my call).
    `cambio winprob train|eval`; `cambio table` shows each player's chance as a badge.
    Done (#67, #68): 0.10 bits a view better than chance (the favourite wins 44.7% vs 27.4%;
    56% from round 4); the card predictor's input adds nothing measurable (1.368 vs 1.369
    nats); see docs/experiments.md.

26. [x] **A card predictor for every table size** (the user's call, 2026-12-29): the 3.23
    predictor trained at 2 to 8 players (each game's size uniform), for steadier odds at any
    table. Tables go to 8 (`MAX_SEATS` 6 -> 8; older checkpoints widen on load and play as
    before; careful's call threshold at 7-8 carried over from 5-6, my call, not tuned); the
    table UI seats 7 and 8. Scored by table size against counting and against `predict-6p`.
    `configs/predict/2to8.yml`. Done (#69, #70): better than predict-6p at every size but 6
    (0.007 behind there): 2.322 vs 2.383 nats over 2-8 players (counting 2.490), 2 players
    2.341 vs 2.555; calibration error 0.003-0.010 at every size (predict-6p up to 0.050).

27. [x] **The win model at 2 to 8 players** (the user's call, 2026-12-30): 3.25 retrained at
    every table size the table plays, reading the 2-8 player card predictor (3.26), so the
    table shows win chances at 7 and 8 too. `configs/winprob/2to8.yml`; scored by table size
    against chance and against `runs/winprob` at 2-6. Done (#71, #72): 1.620 nats vs chance
    1.787 over 2-8 (favourite wins 39.9% vs 22.6%; at 8 players 33.4% vs 17.4%); at 2-6 the
    same as `runs/winprob` (1.366 vs 1.368).

28. [x] **The win model at the call** (the user's call, 2026-12-30): `cambio winprob call
    CKPT` scores the favourite only at the moment Cambio is called, from every player's view,
    against chance and against "the caller wins". 2-8 players: 55.4% (chance 24.6%, the
    caller 51.9%); from the caller's own view 61.4% (57.0%). It gives the caller 46.8% on
    average against the 51.9% they win (docs/experiments.md).

## Phase 4: variations of optimal play

1. **Memory-cap sweep.** Train at caps ∞, 8, 6, 5, 4, 3, 2 (`configs/train/memory5.yml` is the template); plot strength against cap; mixed tables (capped vs uncapped).
2. **What a capped agent keeps.** From FORGET decisions: own vs opponent cards, high vs low cards, by game phase and table size.
3. **Card counting on/off** (`discard_counts`): how much the discard pile's contents are worth.
4. **Rule variants.** `snap_others` (standard since 2026-12-27, the user's call; first: the `slam` preset, owner first, 2026-12-26: no change, the move is rare; `slam-open`, everyone offered every slam: the net learns never to slam, 0.26 vs careful; see docs/experiments.md), `lock_caller`, `snap_match: value`, mandatory powers: how strategy and game length change. Cross-play: a model trained on one variant playing another.

## Phase 5: understanding the players

1. **Same deal, every generation.** Review a run with `sample_same_deal: true` (or `cambio sample --same-deal`) to watch one deal played by every generation; add a side-by-side view that lines up the generations' decisions on that deal and marks where they first differ.
2. **Behaviour report** (`cambio analyze`): aggregate decisions over many games, by table size and memory cap: when it calls Cambio (against its estimated and true totals), draw-from-discard thresholds, which cards it peeks and switches, slam rates, power use. Compared side by side with the heuristic.
3. **Probes.** Linear probes on the trunk's hidden states for quantities the model was never told: its own true total, each opponent's total, cards left in the deck, who is winning. Where they are readable, and from which layer.
4. **Attention and attribution.** Which card positions a decision attends to; integrated gradients over input features.
5. **Features and interventions.** Sparse autoencoders on the trunk; patch activations to test whether a found feature causes a behaviour.
6. **Distilled strategy.** Fit a small decision tree or rule list to the model's choices; report how much strength it keeps. The readable result: a strategy guide written by the model.

## Later

- Play against the bot (CLI, then the web).
- Variable deck counts and 7-8 player tables (`MAX_SEATS` is a constant; the net is size-agnostic).
