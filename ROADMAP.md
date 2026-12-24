# Roadmap

The goal: the strongest Cambio players we can train, at every table size from 2 to 6 and under
different memory limits, and then an understanding of *how* they play. Ship one item per PR, in
order within a phase; record each experiment's config, commit and result in
`docs/experiments.md`. Strength is always the **relative win rate** from `cambio eval`: win share
x table size (1.0 = parity), averaged over n = 2..6.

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

## Phase 2: simulation throughput

Measure first, then speed up the slowest part.

1. **Profile** a training iteration: engine steps, `View` + encoding, inference, PPO update.
2. **Encode from engine state** straight into numpy buffers (skip the `View` object), proven identical to the `View` encoder by a test.
3. **Native engine.** Port the engine to Rust (PyO3) or Numba behind the same interface; a differential test plays both on the same seeds and actions and fails on any difference. The Python engine stays the readable reference. Target 10-50x.
4. **Actor/learner pipeline.** Persistent workers with shared-memory weights, larger inference batches, learner on MPS; report decisions/s and GPU/CPU use.

## Phase 3: learning quality

1. **PPO tuning**, judged on the ladder: entropy and learning-rate schedules, batch size, GAE λ, network size. One change per run.
2. **Table-size balance.** Sample table sizes by how far each is from its best (a curriculum), so no size is neglected; report the worst size, not only the mean.
3. **League.** Prioritized fictitious self-play (opponents sampled by how often they beat the learner) and exploiter agents trained only to beat the current main agent, to keep the main agent robust.
4. **Exploitability proxy.** Train a fresh best-response agent against a frozen model; how much it wins is how exploitable the model is.
5. **Reward variants.** Win share (now) vs score margin vs rank; check which makes the strongest *winner*.
6. **Decision-time search.** Determinized rollouts or information-set MCTS using the value head, for the calls that matter most (Cambio calls, king swaps). Measure strength gained per unit of compute.

## Phase 4: variations of optimal play

1. **Memory-cap sweep.** Train at caps ∞, 8, 6, 5, 4, 3, 2 (`configs/train/memory5.yml` is the template); plot strength against cap; mixed tables (capped vs uncapped).
2. **What a capped agent keeps.** From FORGET decisions: own vs opponent cards, high vs low cards, by game phase and table size.
3. **Card counting on/off** (`discard_counts`): how much the discard pile's contents are worth.
4. **Rule variants.** `snap_others`, `lock_caller`, `snap_match: value`, mandatory powers: how strategy and game length change. Cross-play: a model trained on one variant playing another.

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
