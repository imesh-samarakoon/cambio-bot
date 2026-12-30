# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

cambio-bot trains neural agents to play the card game Cambio by self-play, 1v1 (2 players) for
now (`actions.TABLE_SIZES`, the default for training and every eval command; the engine and the
network handle 2 to 8, `actions.MAX_SEATS`, 6 until 2026-12-29) and under different memory limits, then studies how they play. `ROADMAP.md` is the
ordered plan (one item per PR); `docs/rules.md` is the rules as implemented, with every
assumption; `docs/experiments.md` logs each training run's config, commit and result;
`docs/how-it-works.md` is the non-technical tour (keep it true when what a network sees, does
or learns changes).

## Commands

```bash
make setup     # .venv + editable install with dev deps
make test      # all tests in parallel (~10 s); make test-fast skips `slow`
make lint      # ruff; `ruff check --fix` sorts imports
make check     # lint + test-fast: run before every PR
make bench     # engine decisions/s on one core
make sweep     # ROADMAP 3.7 in the background (scripts/sweep.sh; resumable); sweep-status, sweep-stop;
               # a sweep is a directory of configs: SWEEP=sweep-1v1 (default) or SWEEP=sweep (4 players)
.venv/bin/cambio play heuristic random random --seed 3      # print one game
.venv/bin/cambio eval heuristic random --games 400          # by table size
.venv/bin/cambio eval runs/base/latest.pt heuristic --memory 5 --opp-memory 5
.venv/bin/cambio ladder runs/base [runs/other ckpt.pt ...]   # ratings vs the gauntlet, by n
.venv/bin/cambio train --config configs/train/base.yml [--name X] [--iterations N] [--resume ckpt.pt]
.venv/bin/cambio review runs/base                          # step through a run's sample games
.venv/bin/cambio plot runs/base [runs/other ...]           # learning curves -> runs/base/curves.png
.venv/bin/cambio info runs/base runs/base/latest.pt        # commit, rules hash, config that made it
.venv/bin/cambio profile --checkpoint runs/base/latest.pt  # where a training iteration's time goes
.venv/bin/cambio sample runs/base [--same-deal]             # sample games from its checkpoints
.venv/bin/cambio --rules slam-open slams runs/x/latest.pt    # slam windows: known, blind, missed
.venv/bin/cambio --rule snap_owner_first=true eval ...           # any rule override, any command
.venv/bin/cambio human [--opponent careful] [--probs]          # play it yourself; record + Elo in runs/human/
.venv/bin/cambio predict train [--config configs/predict/2to8.yml]  # card predictor (3.23, 3.26); eval|show CKPT
.venv/bin/cambio table [--players 4] [--probs]                   # play 2-8 players in the browser
.venv/bin/cambio winprob train [--config configs/winprob/2to8.yml]  # win model (3.25, 3.27); eval|call CKPT
```

Single test: `.venv/bin/python -m pytest tests/test_engine.py::test_name -q`.

Long queues (`scripts/sweep.sh` is the pattern): run the code from a detached worktree, since
`python -m` puts the current folder first on `sys.path`; wrap in `caffeinate -dims -w $$`; record
the queue's pid and stop by its whole process tree, collected before killing anything (workers
become orphans once their parent is gone); write result files whole (`.part` then `mv`).

## Architecture

**The rules live in one place: `cambio/game/`.** `rules.py` (`Rules`: every variant knob) +
`presets/*.yml` + `engine.py` (`Game`, the only code that applies rules). Nothing outside
`cambio/game` encodes a rule; a variant is a preset or an override, never a code change.
New rule ambiguity -> a knob in `Rules`, a line in docs/rules.md's assumptions table, a test.

- `game/engine.py`: every decision (including out-of-turn slams and FORGET) is a `step` by
  `game.actor`; `legal_actions()`; `view(p)` is everything p may know (`View.looked`: the
  opponent card a king showed, while deciding; not yet encoded for the network). Seeded `random.Random`
  only. Memory is exact and per seat, `memory=None` (perfect) or a cap.
- `game/actions.py`: one fixed action space (6 fixed + `MAX_SEATS x MAX_SLOTS` slot actions);
  slot actions use seats *relative to the actor*.
- `env/encode.py`: `View` -> arrays (48 position tokens + a global vector + legal mask). Reads
  only the View: `test_encoding_sees_only_what_the_player_knows` fails on a leak. A net with
  `history` reads `hist_dim(history)` more columns per token (the public move history, from
  `Game.view(p, history=True)`; the runner asks for it when an agent's `history` is set).
  `history` is how many of each seat's last turns it reads: `true` is the original 3 (old
  checkpoints), an int that many, up to the `MAX_HIST_TURNS` the game keeps; base.yml has 6.
  `truth(g, p)` is the belief heads' targets, from the game, never an input.
- `env/runner.py`: `play(games, seats)` runs many games, batching each agent's decisions.
- `agents/`: `RandomAgent`, `HeuristicAgent` (the simple yardstick), `CarefulAgent`
  (`careful.py`: card counting, opponent tracking, learns its hand to slam; the strong
  yardstick), `NeuralAgent` (optionally records decisions for training).
- `human.py`: `cambio human` (3.22): a terminal game against any agent, the human asked every slam
  window (`Game(ask_always=...)`), card-counting probabilities, each game saved to
  `runs/human/games.jsonl`, an Elo from `ladder.fit` against the gauntlet calibrated at two
  players under the rules in play (cached per rules hash).
- `table.py`: `cambio table`: 2-8 player games in the browser (`web/table.html`, served from
  this process on 127.0.0.1): corners, 2-column hands, the turns go round one decision at a
  time; hover a hidden card or the deck for probabilities (`predict.read_table`: the card
  predictor, `runs/predict-2to8` else `runs/predict-6p`, or counting without one; win
  chances only at the table sizes the win model was trained at). Reuses `human.Table` for the move text; games recorded
  with `players` (only heads-up ones count toward the human Elo).
- `nn/model.py`: `CambioNet`, transformer over position tokens, pointer policy head, per-seat
  win-share value head; belief heads (`belief`: each card's class, each seat's total, auxiliary
  losses in `ppo.belief_loss`). `belief` and `history` default off in `NetConfig` (old checkpoints
  load) and are on in `base.yml` (1v1 only since 2026-12-26). **Feed-forward on purpose**: no RNN, so the engine's memory cap binds.
  Only card positions attend (`skip_empty`), packed to the longest row: about half the
  arithmetic; checkpoints saved before it load with `skip_empty=False` and play as trained.
  `MAX_SEATS` went from 6 to 8 (2026-12-29): `fit_seats` widens a 6-seat checkpoint on load
  (`load_state`; zeros for every new seat's inputs and outputs), so it computes what it did.
  The learner's trunk runs on at most `trunk_rows` (1,024) rows at a time, sorted by length:
  the same function, 1.4-2x faster updates on MPS (ROADMAP 2.11). `micro_batch` splits a
  minibatch's forward/backward into pieces before one optimizer step: the same update in less
  memory (a 16,384 minibatch does not fit at once on 16 GB); with it the batch stays in host
  memory and each piece moves to the device as it is used. `privileged` (`NetConfig`) makes a
  net read the true card at every position too (`true_cards=`, from `encode.truth`): the
  privileged critic (`critic: privileged`, ROADMAP 3.20), a net of its own whose value is the
  advantage's baseline; training only, kept in checkpoints as `critic`, never played.
- `train/`: `config.py` (`TrainConfig` from `configs/train/*.yml`), `rollout.py` (worker
  processes play games and compute GAE), `ppo.py` (decoupled PPO update, league snapshots,
  eval, checkpoints and `metrics.jsonl` in `runs/<name>/`; the workers play the next batch
  while the learner updates, one update of lag), `profile.py` (`cambio profile`: rollouts, update
  and evaluation timed by section, by wrapping the real functions, not copies).
- `train/predict.py`: `cambio predict` (3.23, a side project): a `CambioNet` trained only on its
  belief card head, supervised, at 6 players (`base.yml`) or 2 to 8 (`2to8.yml`, 3.26) on games by fixed agents (careful), every player's
  view sampled at every decision; scored in nats per hidden card against the deck prior and
  exact card counting (`human.unseen`), by whose card, whether anyone looked at it, and table size.
- `train/winprob.py`: `cambio winprob` (3.25): a `CambioNet` whose value head is trained,
  supervised on outcomes, to give each player's chance of winning from one player's View plus
  the card predictor's distributions (`card_probs` on the slot tokens; `predictor: null` without
  them); 2-6 players (`base.yml`) or 2-8 (`2to8.yml`, 3.27), careful. Shares `predict.fit` (the loop) and `predict.generate` (the
  data). `cambio table` shows its chances when `runs/winprob-2to8` or `runs/winprob` exists.
- `stamp.py`: run metadata: `stamp(rules, config)` (git commit, `-dirty` if uncommitted, rules
  hash, observation layout, versions) in `runs/<name>/run.json` per start/resume and in every
  checkpoint; loading warns on other rules, refuses another observation layout.
- `eval/samples.py`: a game saved as deal + actions (+ the model's top actions and win
  estimates); `replay` rebuilds every state from the seed and words every step. Training saves
  `sample_games` of them at evenly spaced generations into `runs/<name>/games/`.
- `eval/review.py`: the terminal viewer (`cambio review`): turn by turn, every hand, what each
  player knows, what the model weighed.
- `eval/ladder.py`: `cambio ladder`: the gauntlet (`configs/ladder.yml`) calibrated on its own
  tables, then each checkpoint rated against it with the gauntlet held fixed (Plackett-Luce
  "who wins", Elo scale, heuristic = 1000, per table size). Writes `runs/<name>/ladder.json`.
- `agents/specs.py`: `make_agent("heuristic:call_threshold=4" | "random" | "x.pt")`, the one
  place a string becomes an agent.
- `eval/curves.py`: `metrics.jsonl` -> learning-curve panels (`cambio plot`; matplotlib, `.[plot]`).
- `eval/duplicate.py`: `cambio duplicate`: every deal with the candidate in every seat; how much
  the deal decides (`deal_kappa`) and the win rate with each deal's luck cancelled (3.15).
- `eval/behaviour.py`: behaviour checks read against the true game: `cambio keep` (3.12: does it
  value a card it could slam later?) and `cambio slams` (3.21: slam windows, slams of known and
  blind cards, missed matches, and P(slam its own known red king or joker) by whether an
  opponent knows it).
- `eval/arena.py`: `evaluate(candidate, opponent, rules, sizes, ...)`; headline metric is the
  relative win rate (win share x n, 1.0 = parity), at `TABLE_SIZES` (2) by default.

## Rules for changes

- The Python engine is the reference: a faster engine (ROADMAP phase 2) must pass a
  differential test against it on the same seeds and actions.
- Engine changes keep `test_random_play_keeps_invariants` green (card conservation, exact
  memory, caps) and add a test for the rule touched.
- Compare models only through `cambio eval` / the arena or `cambio ladder`, on shared seeds;
  report every table size measured, not only the mean. Ladder ratings are comparable only under the
  same gauntlet: changing `configs/ladder.yml` gets a note in docs/experiments.md.
- A training-relevant change (rules, encoding, net, PPO) gets an entry in docs/experiments.md
  with the config and the result.
- Changing the observation encoding or action space invalidates old checkpoints: say so in the PR
  (`stamp.observation()` makes loading one fail with the commit that can still run it).
- `standard` changed on 2026-12-27 (anyone may slam anyone's card; only who remembers a match is
  asked). Runs and checkpoints from before then say `rules: standard` but played what is now the
  `classic` preset (their stamps hold the full rules; `cambio info` flags the mismatch): compare
  or resume them with `--rules classic`, and never put pre- and post-change results in one
  table without saying so.
- Train from a clean working tree when the result matters: the stamp says `-dirty` otherwise.
  Changing the engine can make old sample games replay differently; `cambio review` warns.
