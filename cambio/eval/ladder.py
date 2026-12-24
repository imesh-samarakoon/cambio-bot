"""The rating ladder: every checkpoint on one scale, by table size (``cambio ladder``).

**The gauntlet** is a fixed field of reference players (``configs/ladder.yml``): random, heuristic
variants and frozen milestone checkpoints. It is calibrated once per ladder: tables drawn from
the gauntlet alone, ratings fitted by maximum likelihood. A **candidate** (any checkpoint) then
sits at tables with players drawn from the gauntlet, and only its own rating is fitted, with the
gauntlet's held fixed. So a candidate's rating does not depend on which other candidates are
rated beside it, and a checkpoint from last week and one from today are on the same scale:
"beats the heuristic but lost to last week's model" shows up as a lower number.

**The model** is Plackett-Luce's first choice ("who wins this table"): each player has a
strength ``g``; at a table, player i wins with probability ``g_i / sum of g at the table``.
Outcomes are win shares (a tied win is split), which is exactly what the agents are trained to
maximise; places below first do not count. Ratings are on the Elo scale,
``anchor_rating + 400 log10(g / g_anchor)``: 400 points is 10:1 odds heads-up, and at any table
size a player 400 points above another is 10 times as likely to win. Each table size gets its
own ratings (a player's strength need not be the same at 2 as at 6); the headline is their mean.
Errors are one standard error from the curvature of the likelihood.

Seeds are shared: every candidate plays the same deals against the same gauntlet draws, so two
checkpoints are compared on identical games.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from cambio.agents.base import Agent
from cambio.agents.specs import make_agent
from cambio.env.runner import play
from cambio.game import Game, Rules

SCALE = 400 / math.log(10)  # Elo points per unit of log strength
PRIOR_GAMES = 1.0  # virtual heads-up games (one won, one lost) against the anchor, per player


@dataclass
class Rating:
    by_n: dict[int, tuple[float, float]] = field(default_factory=dict)  # n -> (rating, stderr)
    games: dict[int, int] = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return sum(r for r, _ in self.by_n.values()) / len(self.by_n)

    @property
    def mean_se(self) -> float:
        return math.sqrt(sum(s * s for _, s in self.by_n.values())) / len(self.by_n)

    def as_dict(self) -> dict:
        return {"mean": round(self.mean, 1), "mean_se": round(self.mean_se, 1),
                "by_n": {str(n): [round(r, 1), round(s, 1)] for n, (r, s) in self.by_n.items()},
                "games": {str(n): g for n, g in self.games.items()}}


@dataclass
class Gauntlet:
    names: list[str]
    specs: list[str]
    anchor: str = "heuristic"
    anchor_rating: float = 1000.0

    @classmethod
    def load(cls, path: str | Path) -> Gauntlet:
        raw = yaml.safe_load(Path(path).read_text())
        players = raw["players"]
        g = cls([p["name"] for p in players], [str(p["agent"]) for p in players],
                raw.get("anchor", "heuristic"), float(raw.get("anchor_rating", 1000)))
        if g.anchor not in g.names:
            raise ValueError(f"anchor {g.anchor!r} is not in the gauntlet {g.names}")
        if len(set(g.names)) != len(g.names):
            raise ValueError("gauntlet names must be unique")
        missing = [s for s in g.specs if s.endswith(".pt") and not Path(s).exists()]
        if missing:
            raise FileNotFoundError(f"gauntlet checkpoints not found: {missing}")
        return g


# ------------------------------------------------------------------ fitting


def _games_arrays(tables: list[list[int]], shares: list[list[float]], k: int):
    """Per game: counts [G, k] of each player's seats and summed win shares [G, k]."""
    seats = np.zeros((len(tables), k))
    wins = np.zeros((len(tables), k))
    for g, (t, s) in enumerate(zip(tables, shares, strict=True)):
        for p, w in zip(t, s, strict=True):
            seats[g, p] += 1
            wins[g, p] += w
    return seats, wins


def fit(tables: list[list[int]], shares: list[list[float]], k: int, anchor: int,
        fixed: dict[int, float] | None = None, iters: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood log strengths (anchor = 0) and their standard errors.

    ``tables[g]`` lists the player index in each seat of game g, ``shares[g]`` each seat's win
    share. Players in ``fixed`` (index -> log strength) are held at that value. Every free player
    gets ``PRIOR_GAMES`` won and lost heads-up games against the anchor, so a player that never
    wins has a finite rating. Fitted by minorise-maximise (Hunter 2004), then the standard
    errors from the observed information with the anchor and fixed players held.
    """
    fixed = dict(fixed or {})
    fixed.setdefault(anchor, 0.0)
    seats, wins = _games_arrays(tables, shares, k)
    free = [i for i in range(k) if i not in fixed]
    theta = np.zeros(k)
    for i, v in fixed.items():
        theta[i] = v
    w_tot = wins.sum(0) + PRIOR_GAMES
    for _ in range(iters):
        gam = np.exp(theta)
        denom_g = seats @ gam  # strength at each table
        den = (seats / denom_g[:, None]).sum(0) + 2 * PRIOR_GAMES / (gam + gam[anchor])
        new = theta.copy()
        new[free] = np.log(w_tot[free] / den[free])
        if np.max(np.abs(new - theta)) < 1e-10:
            theta = new
            break
        theta = new
    # observed information: per game, diag(p) - p p^T over players, p = seats * g / table sum
    gam = np.exp(theta)
    p = seats * gam / (seats @ gam)[:, None]
    info = np.diag(p.sum(0)) - p.T @ p
    q = gam / (gam + gam[anchor])  # the prior's heads-up games against the anchor
    info[np.arange(k), np.arange(k)] += 2 * PRIOR_GAMES * q * (1 - q)
    se = np.zeros(k)
    if free:
        cov = np.linalg.inv(info[np.ix_(free, free)])
        se[free] = np.sqrt(np.diag(cov))
    return theta, se


# ------------------------------------------------------------------ playing


def _tables(rng: random.Random, pool: int, n: int, games: int, seat_first: int | None = None):
    """Random tables of n distinct pool players (repeats only if the pool is smaller than n);
    with ``seat_first``, that player (a candidate, index ``pool``) takes one seat, rotating."""
    out = []
    for i in range(games):
        others = n - (seat_first is not None)
        if pool >= others:
            t = rng.sample(range(pool), others)
        else:
            t = [rng.randrange(pool) for _ in range(others)]
        if seat_first is not None:
            t.insert(i % n, seat_first)
        out.append(t)
    return out


def _play(agents: list[Agent], tables, rules: Rules, n: int, seed: int, memory):
    games = [Game(rules, n, seed=seed + 1000 * n + i, memory=memory)
             for i in range(len(tables))]
    play(games, [[agents[p] for p in t] for t in tables])
    return [list(g.shares) for g in games]


def _rating(theta: float, se: float, anchor_rating: float) -> tuple[float, float]:
    return anchor_rating + SCALE * theta, SCALE * se


def calibrate(g: Gauntlet, agents: list[Agent], rules: Rules, sizes, games: int,
              seed: int = 20_000, memory=None) -> tuple[dict[str, Rating], dict[int, np.ndarray]]:
    """Rate the gauntlet on tables drawn from itself. Returns ratings by name and, per size,
    the log strengths that candidates are then rated against."""
    k = len(g.names)
    anchor = g.names.index(g.anchor)
    ratings = {name: Rating() for name in g.names}
    thetas = {}
    for n in sizes:
        rng = random.Random(seed + n)
        tables = _tables(rng, k, n, games)
        shares = _play(agents, tables, rules, n, seed, memory)
        theta, se = fit(tables, shares, k, anchor)
        thetas[n] = theta
        for i, name in enumerate(g.names):
            ratings[name].by_n[n] = _rating(theta[i], se[i], g.anchor_rating)
            ratings[name].games[n] = sum(i in t for t in tables)
    return ratings, thetas


def rate(candidate: Agent, g: Gauntlet, agents: list[Agent], thetas: dict[int, np.ndarray],
         rules: Rules, sizes, games: int, seed: int = 30_000, memory=None) -> Rating:
    """One candidate at tables with gauntlet players, gauntlet ratings held fixed."""
    k = len(g.names)
    anchor = g.names.index(g.anchor)
    out = Rating()
    pool = agents + [candidate]
    for n in sizes:
        rng = random.Random(seed + n)  # same draws and deals for every candidate
        tables = _tables(rng, k, n, games, seat_first=k)
        shares = _play(pool, tables, rules, n, seed, memory)
        fixed = {i: float(thetas[n][i]) for i in range(k)}
        theta, se = fit(tables, shares, k + 1, anchor, fixed=fixed)
        out.by_n[n] = _rating(theta[k], se[k], g.anchor_rating)
        out.games[n] = games
    return out


def gauntlet_agents(g: Gauntlet, rules: Rules) -> list[Agent]:
    return [make_agent(spec, rules, seed=100 + i) for i, spec in enumerate(g.specs)]


# ------------------------------------------------------------------ reporting


def table(rows: list[tuple[str, Rating]], sizes) -> str:
    width = max([len(name) for name, _ in rows] + [6])
    head = f"  {'player':<{width}}  " + "  ".join(f"  n={n}" for n in sizes) + "    mean   (±)"
    lines = [head]
    for name, r in rows:
        cells = "  ".join(f"{r.by_n[n][0]:6.0f}" for n in sizes)
        lines.append(f"  {name:<{width}}  {cells}  {r.mean:6.0f}  {r.mean_se:4.0f}")
    return "\n".join(lines)


def regressions(rows: list[tuple[str, Rating]], z: float = 2.0) -> list[str]:
    """Plain-words warnings: the last candidate below an earlier one by more than z standard
    errors of the difference (overall, or at one table size)."""
    if len(rows) < 2:
        return []
    last_name, last = rows[-1]
    out = []
    best_name, best = max(rows[:-1], key=lambda nr: nr[1].mean)
    gap = best.mean - last.mean
    if gap > z * math.hypot(best.mean_se, last.mean_se):
        out.append(f"{last_name} is {gap:.0f} points below {best_name} overall")
    for n, (r, s) in last.by_n.items():
        name, other = max(rows[:-1], key=lambda nr: nr[1].by_n[n][0])
        gap = other.by_n[n][0] - r
        if gap > z * math.hypot(other.by_n[n][1], s):
            out.append(f"{last_name} is {gap:.0f} points below {name} at {n} players")
    return out


def save(path: str | Path, gauntlet: Gauntlet, settings: dict, gauntlet_ratings: dict,
         candidates: list[tuple[str, Rating]], rules: Rules | None = None,
         candidate_stamps: dict[str, str] | None = None) -> None:
    from cambio.stamp import git_commit, rules_hash

    settings = {**settings, "commit": git_commit(),
                "rules_hash": rules_hash(rules) if rules else None}
    Path(path).write_text(json.dumps({
        "settings": settings,
        "candidate_stamps": candidate_stamps or {},
        "gauntlet": {"anchor": gauntlet.anchor, "anchor_rating": gauntlet.anchor_rating,
                     "players": dict(zip(gauntlet.names, gauntlet.specs, strict=True))},
        "gauntlet_ratings": {k: v.as_dict() for k, v in gauntlet_ratings.items()},
        "candidates": {k: v.as_dict() for k, v in candidates},
    }, indent=2))
