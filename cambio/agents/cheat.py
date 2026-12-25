"""A cheating player (ROADMAP 3.9): any agent, shown every card in every hand.

``CheatAgent`` hands its inner agent the views it would get if its memory held every card on
the table: its own hand and every opponent's, always and exactly. The deck's order stays hidden
(that would be a different game: knowing the next draw). The inner agent's rules are unchanged,
so ``cheat:base=careful`` is careful with perfect sight: it knows every total, so its calls,
swaps and kings use true values instead of estimates. ``call_lead`` (careful's lead over the
best opponent needed to call) matters once totals are exact.

What it measures: how far above a fair player perfect information goes. Cambio is lucky (the
deal and the draws), so even a cheater wins far from every game; the gap between the cheater
and the best fair player bounds the headroom left to a fair one.

The cheater needs the games themselves: ``env.runner.play`` hands them over through ``bind``.
"""

from __future__ import annotations

from dataclasses import replace

from cambio.agents.base import Agent
from cambio.game.engine import Game, View


def sight(g: Game, p: int) -> dict[tuple[int, int], int]:
    """Every card in every hand, keyed as a View's memory is: (relative seat, slot)."""
    return {(g.rel(o, p), s): c for o in range(g.n) for s, c in enumerate(g.hands[o]) if c >= 0}


class CheatAgent(Agent):
    def __init__(self, inner: Agent, name: str = "cheat"):
        self.inner = inner
        self.name = name
        self.games: list[Game] | None = None

    def bind(self, games: list[Game]) -> None:
        self.games = games
        if hasattr(self.inner, "bind"):
            self.inner.bind(games)

    def act_batch(self, views: list[View], ctx) -> list[int]:
        if self.games is None:
            raise RuntimeError("a cheater needs the games: play it through env.runner.play")
        seen = [replace(v, memory=sight(self.games[gi], seat))
                for v, (gi, seat) in zip(views, ctx, strict=True)]
        return self.inner.act_batch(seen, ctx)
