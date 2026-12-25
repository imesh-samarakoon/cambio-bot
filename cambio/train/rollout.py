"""Self-play rollouts, run in worker processes: play games, return PPO-ready decision arrays.

Each worker gets the learner's weights (and maybe one past snapshot), plays its share of games
with batched inference, and returns every learner decision with its advantage and the final
win shares seen from the deciding seat (the value target).
"""

from __future__ import annotations

import random
import time

import numpy as np
import torch

from cambio.agents.neural import NeuralAgent
from cambio.agents.specs import make_agent
from cambio.env.runner import play
from cambio.game import Game, load_rules
from cambio.game import actions as A
from cambio.nn.model import CambioNet, NetConfig
from cambio.train.league import head_to_head


def _init_worker():
    torch.set_num_threads(1)


def collect(task: dict) -> dict:
    t0 = time.perf_counter()
    cfg = task["cfg"]
    rng = random.Random(task["seed"])
    rules = load_rules(cfg["rules"], **cfg["rules_overrides"])
    net = CambioNet(NetConfig(**cfg["net"]))
    net.load_state_dict(task["weights"])
    net.eval()
    learner = NeuralAgent(net, rules.values, record=True, discard_counts=cfg["discard_counts"],
                          seed=task["seed"])
    opp = None
    if isinstance(task.get("opponent"), str):   # a fixed opponent by spec: careful, x.pt, ...
        opp = make_agent(task["opponent"], rules, seed=task["seed"] + 1)
    elif task.get("opponent") is not None:
        onet = CambioNet(NetConfig(**cfg["net"]))
        onet.load_state_dict(task["opponent"])
        onet.eval()
        opp = NeuralAgent(onet, rules.values, discard_counts=cfg["discard_counts"],
                          seed=task["seed"] + 1, name="snapshot")

    games, seats, league = [], [], []   # league: (game index, the learner's seat)
    weights = task.get("size_weights")   # the curriculum's (None: uniform)
    for _ in range(task["games"]):
        n = rng.choices(cfg["players"], weights)[0] if weights else rng.choice(cfg["players"])
        mem = [rng.choice(cfg["memory"]) for _ in range(n)]
        games.append(Game(rules, n, seed=rng.getrandbits(48), memory=mem))
        if opp is not None and rng.random() < cfg["league_frac"]:
            me = rng.randrange(n)
            league.append((len(games) - 1, me))
            seats.append([learner if p == me else opp for p in range(n)])
        else:
            seats.append([learner] * n)
    play(games, seats)
    out = _to_batch(learner.buffer, games, cfg["gae_lambda"])
    # how the learner fared against the snapshot: its mean head-to-head chance per league game
    xs = [head_to_head(games[i].shares[me], games[i].n) for i, me in league]
    out["league_x"] = np.asarray([sum(xs) / len(xs) if xs else 0.0])
    out["league_games"] = np.asarray([len(xs)])
    out["play_s"] = np.asarray([time.perf_counter() - t0])
    return out


def _to_batch(buffer: list[dict], games: list[Game], lam: float) -> dict:
    cat = {k: np.concatenate([b[k] for b in buffer]) for k in buffer[0]}
    ctx = cat.pop("ctx")
    m = len(ctx)
    adv = np.zeros(m, dtype=np.float32)
    shares = np.zeros((m, A.MAX_SEATS), dtype=np.float32)
    # group decisions by (game, seat); buffer order is chronological
    traj: dict[tuple[int, int], list[int]] = {}
    for i, (gi, seat) in enumerate(ctx):
        traj.setdefault((int(gi), int(seat)), []).append(i)
    value = cat["value"]
    for (gi, seat), idx in traj.items():
        g = games[gi]
        rel = [g.shares[(seat + r) % g.n] for r in range(g.n)]
        shares[idx, : g.n] = rel
        reward = rel[0]
        last = 0.0
        for k in range(len(idx) - 1, -1, -1):
            i = idx[k]
            nxt = reward if k == len(idx) - 1 else value[idx[k + 1]]
            delta = nxt - value[i]
            last = delta + lam * last if k < len(idx) - 1 else delta
            adv[i] = last
    cat["adv"] = adv
    cat["shares"] = shares
    cat["n_games"] = np.asarray([len(games)])
    cat["mean_len"] = np.asarray([m / len(games)])
    return cat
