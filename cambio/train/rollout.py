"""Self-play rollouts, run in worker processes: play games, return PPO-ready decision arrays.

Each worker gets the learner's weights (and maybe one past snapshot), plays its share of games
with batched inference, and returns every learner decision with its advantage and the final
win shares seen from the deciding seat (the value target). With a privileged critic's weights
(``task["critic"]``) the advantages are measured from its values, not the network's own.
"""

from __future__ import annotations

import math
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
    critic = None
    if task.get("critic") is not None:   # a privileged critic (3.20): the baseline, from the truth
        critic = CambioNet(NetConfig(**cfg["critic_net"]))
        critic.load_state_dict(task["critic"])
        critic.eval()
    learner = NeuralAgent(net, rules.values, record=True, discard_counts=cfg["discard_counts"],
                          seed=task["seed"],
                          targets=net.cfg.belief or cfg.get("shaping", 0) > 0, critic=critic,
                          kinds=cfg.get("kind_weight", 0) > 0)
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
    out = _to_batch(learner.buffer, games, cfg["gae_lambda"], cfg.get("reward", "win"),
                    cfg.get("margin_temp", 5.0), cfg.get("shaping", 0.0),
                    cfg.get("shaping_kind", "potential"))
    # how the learner fared against the snapshot: its mean head-to-head chance per league game
    xs = [head_to_head(games[i].shares[me], games[i].n) for i, me in league]
    out["league_x"] = np.asarray([sum(xs) / len(xs) if xs else 0.0])
    out["league_games"] = np.asarray([len(xs)])
    out["play_s"] = np.asarray([time.perf_counter() - t0])
    return out


REWARDS = ("win", "rank", "margin")


def outcome(g: Game, kind: str = "win", temp: float = 5.0) -> list[float]:
    """What each seat earned, as shares of 1 (the value head's target is a distribution over
    seats, and a seat's reward is its share; parity is 1/n under every kind):

    - ``win``: its win share (1 to the lowest hand, split on a tie);
    - ``rank``: its Borda share: the seats it beat (a lower hand), ties counting half, over all
      n (n - 1) / 2 such pairs;
    - ``margin``: softmax(-score / temp): the lower its hand against the others, the more, by
      the margin and not only the order."""
    if kind == "win":
        return list(g.shares)
    s = g.scores
    if kind == "rank":
        beat = [sum((s[p] < s[q]) + 0.5 * (s[p] == s[q]) for q in range(g.n) if q != p)
                for p in range(g.n)]
        return [b / (g.n * (g.n - 1) / 2) for b in beat]
    if kind == "margin":
        lo = min(s)
        e = [math.exp(-(x - lo) / temp) for x in s]
        return [x / sum(e) for x in e]
    raise ValueError(f"unknown reward {kind!r}: one of {', '.join(REWARDS)}")


def _to_batch(buffer: list[dict], games: list[Game], lam: float, kind: str = "win",
              temp: float = 5.0, shaping: float = 0.0, shaping_kind: str = "potential") -> dict:
    """Every decision's advantage (GAE over each seat's own decisions) and value target. With
    ``shaping`` each step also earns potential(next) - potential(now), potential = -shaping x
    the seat's true hand total at its decision and 0 once the game is over (ROADMAP 3.21a):
    potential-based, so every seat's shaped return differs from its real one by a constant of
    the deal, and the best play is unchanged (Ng et al. 1999). ``shaping_kind`` "fall": the
    potential at the end is -shaping x the seat's final total instead of 0, so the last decision
    is credited with the fall up to the end too: no pull towards ending a poor hand's game, and a
    changed objective (the shaped return adds shaping x (total at its first decision - final
    total)). The value target stays the real outcome."""
    cat = {k: np.concatenate([b[k] for b in buffer]) for k in buffer[0]}
    if shaping and "totals" not in cat:
        raise ValueError("shaping needs each decision's true totals: record targets")
    pot = -shaping * cat["totals"][:, 0] if shaping else np.zeros(len(cat["ctx"]), np.float32)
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
        won = outcome(g, kind, temp)
        rel = [won[(seat + r) % g.n] for r in range(g.n)]
        shares[idx, : g.n] = rel
        reward = rel[0]
        end = -shaping * g.scores[seat] if shaping and shaping_kind == "fall" else 0.0
        last = 0.0
        for k in range(len(idx) - 1, -1, -1):
            i = idx[k]
            last_step = k == len(idx) - 1
            nxt = reward if last_step else value[idx[k + 1]]
            shaped = (end if last_step else pot[idx[k + 1]]) - pot[i]
            delta = nxt + shaped - value[i]
            last = delta + lam * last if k < len(idx) - 1 else delta
            adv[i] = last
    cat["adv"] = adv
    cat["shares"] = shares
    cat["n_games"] = np.asarray([len(games)])
    cat["mean_len"] = np.asarray([m / len(games)])
    return cat
