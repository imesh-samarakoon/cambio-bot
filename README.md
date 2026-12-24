# cambio-bot

Using deep learning to build superhuman Cambio players, then learning from them.

Agents learn Cambio by playing each other (PPO self-play against a league of their own past
versions), at every table size from 2 to 6 players, with perfect or capped memory. The rules,
every assumption included, are in [docs/rules.md](docs/rules.md); the plan is in
[ROADMAP.md](ROADMAP.md); training results go in [docs/experiments.md](docs/experiments.md).

## Quick start

```bash
make setup                                        # .venv with torch, numpy, pytest, ruff
make check                                        # lint + tests
.venv/bin/cambio play heuristic random random     # watch one game
.venv/bin/cambio eval heuristic random            # win rates by table size
.venv/bin/cambio train --config configs/train/base.yml --name my-run
.venv/bin/cambio eval runs/my-run/latest.pt heuristic --games 400
```

## How it fits together

```
cambio/game/    the rules (rules.py + presets/) and the one engine that plays them
cambio/env/     View -> tensors (encode.py); many games at once (runner.py)
cambio/agents/  random, heuristic, neural
cambio/nn/      the network: a transformer over card positions
cambio/train/   PPO self-play: rollout workers, league, checkpoints, metrics
cambio/eval/    the arena: relative win rate by table size
configs/train/  one YAML per experiment
```

**Memory limits.** `memory: [5]` in a training config caps every seat at 5 remembered cards; when a
capped player learns a sixth, it must choose what to forget, and that choice is part of what it
learns. The network has no hidden memory of its own, so the cap is real.

**Strength** is the relative win rate: win share x number of players (1.0 = an equal player; the
heuristic scores about 3.5 against random), per table size and averaged over 2..6.
