# cambio-bot

Using deep learning to build superhuman Cambio players, then learning from them.

Agents learn Cambio by playing each other (PPO self-play against a league of their own past
versions), at 4-player tables for now (the engine handles 2 to 6), with perfect or capped memory. The rules,
every assumption included, are in [docs/rules.md](docs/rules.md); a plain-words tour of what the
players see, do and learn is [docs/how-it-works.md](docs/how-it-works.md); the plan is in
[ROADMAP.md](ROADMAP.md); training results go in [docs/experiments.md](docs/experiments.md).

## Quick start

```bash
make setup                                        # .venv with torch, numpy, pytest, ruff
make check                                        # lint + tests
.venv/bin/cambio play heuristic random random     # watch one game
.venv/bin/cambio eval heuristic random            # win rates by table size
.venv/bin/cambio train --config configs/train/base.yml --name my-run
.venv/bin/cambio eval runs/my-run/latest.pt heuristic --games 400
.venv/bin/cambio ladder runs/my-run                # every checkpoint rated against a fixed gauntlet
.venv/bin/cambio eval search:ckpt=runs/my-run/latest.pt careful  # with decision-time search at king swaps
.venv/bin/cambio eval cheat:base=careful,call_max=99,call_lead=4 careful   # a ceiling: sees every hand
.venv/bin/cambio exploit runs/my-run/latest.pt     # exploitability: a best response trained against it
.venv/bin/cambio review runs/my-run                # watch how its play evolved, turn by turn
.venv/bin/cambio kings runs/my-run/latest.pt       # king's swap: how often, and what the net knows
.venv/bin/cambio keep careful runs/my-run/latest.pt  # does it keep a card it could still slam?
.venv/bin/cambio duplicate runs/my-run/latest.pt careful  # how much does the deal decide?
.venv/bin/cambio human                            # play careful yourself: p shows the odds; your Elo as you go
.venv/bin/cambio plot runs/my-run                  # learning curves (runs/my-run/curves.png)
.venv/bin/cambio info runs/my-run/latest.pt        # the commit, rules and config that made it
.venv/bin/cambio profile --checkpoint runs/my-run/latest.pt  # where a training iteration's time goes
make sweep                                        # the scaling sweep in the background (SWEEP=<dir under configs/train>); make sweep-status / sweep-stop
```

**Watching it learn.** Every run saves one self-play game at each of 10 evenly spaced generations
(200 iterations -> generations 20, 40, ... 200). `cambio review runs/<name>` lists them oldest
first and steps through any of them turn by turn: every player's cards, which ones they know,
what they know of others', each move in words, how sure the model was, what else it considered,
and its estimated chance of winning. `sample_same_deal: true` in the config makes every
generation play the same deal, for a like-for-like comparison. For runs that finished before
this, `cambio sample runs/<name>` makes the games from its checkpoints.

## How it fits together

```
cambio/game/    the rules (rules.py + presets/) and the one engine that plays them
cambio/env/     View -> tensors (encode.py); many games at once (runner.py)
cambio/agents/  random, heuristic, careful (a strong hand-written player), neural, search
cambio/nn/      the network: a transformer over card positions
cambio/train/   PPO self-play: rollout workers, league, checkpoints, metrics
cambio/eval/    the arena (win rate by table size); sample games, the terminal reviewer, curves
configs/train/  one YAML per experiment
```

**Memory limits.** `memory: [5]` in a training config caps every seat at 5 remembered cards; when a
capped player learns a sixth, it must choose what to forget, and that choice is part of what it
learns. The network has no hidden memory of its own, so the cap is real.

**The ladder** (`cambio ladder`) puts every checkpoint on one Elo-like scale, per table size,
against a fixed gauntlet (`configs/ladder.yml`: random, heuristic variants, milestone
checkpoints; the heuristic is 1000). 400 points means 10 times as likely to win.

**Strength** is the relative win rate: win share x number of players (1.0 = an equal player; the
heuristic scores about 3.3 against random), per table size and averaged over 2..6.
