"""Duplicate deals (ROADMAP 3.15): how much of a result the deal decides, and a sharper eval.

Every deal is played n times, the candidate in each seat once and the opponent in the others,
as duplicate bridge does: the same seed gives the same hands and the same deck order, and seat 0
always moves first, so a rotation changes only who holds which cards. Two things come out:

- **How much the deal decides.** If the same seat wins in every rotation, the cards decided that
  deal whoever held them. ``same_seat`` is how often that happens; ``expected_same_seat`` is how
  often it would if deals did not matter (each rotation's seat win rates, treated as
  independent); ``deal_kappa`` scales the excess: 0 = the deal does not matter beyond chance,
  1 = the deal decides every game. Play after the deal still has its own luck (reshuffles, the
  order snaps are taken in, a network's sampled moves), counted as "not the deal".
- **A sharper eval.** The relative win rate is the same quantity ``evaluate`` measures, but each
  deal's luck largely cancels across its rotations: ``stderr`` is from the spread of per-deal
  means, ``stderr_plain`` what the same number of independent games would give; their squared
  ratio is how many times fewer games the duplicate needs for the same precision.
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
class DuplicateSize:
    n: int
    deals: int
    share: float  # the candidate's mean win share over every game
    stderr: float  # of the relative win rate, from the spread of per-deal means
    stderr_plain: float  # the same, if the n * deals games were independent
    same_seat: float  # share of deals where the same seat won in every rotation
    expected_same_seat: float  # the same, if deals did not matter
    swept: float  # share of deals the candidate won in every rotation
    shut_out: float  # share of deals the candidate won in no rotation

    @property
    def games(self) -> int:
        return self.n * self.deals

    @property
    def relative(self) -> float:
        return self.share * self.n

    @property
    def deal_kappa(self) -> float:
        """0: the deal matters no more than chance; 1: it decides every game."""
        e = self.expected_same_seat
        return (self.same_seat - e) / (1 - e) if e < 1 else 0.0

    @property
    def games_saved(self) -> float:
        """How many times fewer games the duplicate needs for the plain eval's precision."""
        return (self.stderr_plain / self.stderr) ** 2 if self.stderr > 0 else math.inf


@dataclass
class DuplicateResult:
    by_n: dict[int, DuplicateSize] = field(default_factory=dict)

    def table(self) -> str:
        lines = ["  n  deals   rel   (±)  (± plain)  saved   same seat  (chance)  kappa"
                 "   swept  shut out"]
        for n, r in sorted(self.by_n.items()):
            lines.append(
                f"  {n}  {r.deals:5d}  {r.relative:4.2f}  {r.stderr:4.2f}  {r.stderr_plain:7.2f}"
                f"  {r.games_saved:5.1f}x  {100 * r.same_seat:8.1f}%"
                f"  {100 * r.expected_same_seat:7.1f}%"
                f"  {r.deal_kappa:5.2f}  {100 * r.swept:5.1f}%  {100 * r.shut_out:6.1f}%"
            )
        return "\n".join(lines)


def _winners(shares) -> frozenset[int]:
    return frozenset(p for p, s in enumerate(shares) if s > 0)


def duplicate(
    candidate: Agent,
    opponent: Agent | Callable[[], Agent],
    rules: Rules,
    sizes=TABLE_SIZES,
    deals: int = 1000,
    memory: int | None = None,
    opp_memory: int | None = None,
    seed: int = 10_000,
) -> DuplicateResult:
    """Each of ``deals`` deals played once with the candidate in every seat (seeds shared with
    ``evaluate``'s, so the deals are the ones it plays)."""
    opp = opponent() if callable(opponent) and not isinstance(opponent, Agent) else opponent
    result = DuplicateResult()
    for n in sizes:
        games, seats = [], []
        for d in range(deals):
            for c in range(n):  # rotation c: the candidate in seat c
                mem = [memory if p == c else opp_memory for p in range(n)]
                games.append(Game(rules, n, seed=seed + 1000 * n + d, memory=mem))
                seats.append([candidate if p == c else opp for p in range(n)])
        play(games, seats)
        # shares[d][c][p]: seat p's win share in deal d with the candidate in seat c
        shares = [[games[d * n + c].shares for c in range(n)] for d in range(deals)]
        mine = [[shares[d][c][c] for c in range(n)] for d in range(deals)]
        means = [sum(m) / n for m in mine]
        share = sum(means) / deals
        var_deal = sum((m - share) ** 2 for m in means) / max(deals - 1, 1)
        flat = [x for m in mine for x in m]
        var_game = sum((x - share) ** 2 for x in flat) / max(len(flat) - 1, 1)
        same = sum(len({_winners(s) for s in shares[d]}) == 1 for d in range(deals)) / deals
        # by chance: each rotation's seat win rates, independent across rotations
        q = [[sum(shares[d][c][p] for d in range(deals)) / deals for p in range(n)]
             for c in range(n)]
        expected = sum(math.prod(q[c][p] for c in range(n)) for p in range(n))
        result.by_n[n] = DuplicateSize(
            n=n, deals=deals, share=share,
            stderr=math.sqrt(var_deal / deals) * n,
            stderr_plain=math.sqrt(var_game / len(flat)) * n,
            same_seat=same, expected_same_seat=expected,
            swept=sum(all(x > 0 for x in m) for m in mine) / deals,
            shut_out=sum(all(x == 0 for x in m) for m in mine) / deals,
        )
    return result
