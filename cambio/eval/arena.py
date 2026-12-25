"""Head-to-head evaluation across table sizes: one candidate against a field of one opponent.

The headline number is the candidate's *relative win rate* at each table size: its win share
divided by 1/n, the share of an equal player. 1.0 is parity at any n, 2.0 wins twice its share;
averaging it over n = 2..6 is how a model's strength "generalises across player counts".
Seats rotate so every seat is played equally; seeds are shared across matchups, so two
candidates evaluated on the same seeds face the same deals.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from cambio.agents.base import Agent
from cambio.env.runner import play
from cambio.game import Game, Rules
from cambio.game.actions import TABLE_SIZES


@dataclass
class SizeResult:
    n: int
    games: int
    share: float  # mean win share of the candidate
    score: float  # candidate's mean final hand value
    opp_score: float

    @property
    def relative(self) -> float:
        return self.share * self.n

    @property
    def stderr(self) -> float:
        p = min(max(self.share, 1e-9), 1 - 1e-9)
        return math.sqrt(p * (1 - p) / self.games) * self.n


@dataclass
class EvalResult:
    by_n: dict[int, SizeResult] = field(default_factory=dict)

    @property
    def mean_relative(self) -> float:
        return sum(r.relative for r in self.by_n.values()) / max(len(self.by_n), 1)

    @property
    def worst(self) -> tuple[int, float]:
        """The table size where the candidate does worst, and its relative win rate."""
        n = min(self.by_n, key=lambda k: self.by_n[k].relative)
        return n, self.by_n[n].relative

    def table(self) -> str:
        lines = ["  n  games  win%   rel   (±)    score  opp"]
        for n, r in sorted(self.by_n.items()):
            lines.append(
                f"  {n}  {r.games:5d}  {100 * r.share:4.1f}  {r.relative:4.2f}  "
                f"{r.stderr:4.2f}  {r.score:5.1f}  {r.opp_score:4.1f}"
            )
        lines.append(f"  mean relative win rate: {self.mean_relative:.3f}")
        if self.by_n:
            n, rel = self.worst
            lines.append(f"  worst size: n={n} at {rel:.3f}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        out = {f"rel_n{n}": r.relative for n, r in self.by_n.items()}
        out["rel_mean"] = self.mean_relative
        if self.by_n:
            out["rel_worst"] = self.worst[1]
        return out


def evaluate(
    candidate: Agent,
    opponent: Agent | Callable[[], Agent],
    rules: Rules,
    sizes=TABLE_SIZES,
    games_per_size: int = 200,
    memory: int | None = None,
    opp_memory: int | None = None,
    seed: int = 10_000,
) -> EvalResult:
    opp = opponent() if callable(opponent) and not isinstance(opponent, Agent) else opponent
    result = EvalResult()
    for n in sizes:
        games, seats, cand_seat = [], [], []
        for i in range(games_per_size):
            c = i % n
            mem = [memory if p == c else opp_memory for p in range(n)]
            games.append(Game(rules, n, seed=seed + 1000 * n + i, memory=mem))
            seats.append([candidate if p == c else opp for p in range(n)])
            cand_seat.append(c)
        play(games, seats)
        share = sum(g.shares[c] for g, c in zip(games, cand_seat, strict=True)) / len(games)
        score = sum(g.scores[c] for g, c in zip(games, cand_seat, strict=True)) / len(games)
        opp_score = sum(
            sum(s for p, s in enumerate(g.scores) if p != c) / (n - 1)
            for g, c in zip(games, cand_seat, strict=True)
        ) / len(games)
        result.by_n[n] = SizeResult(n, len(games), share, score, opp_score)
    return result
