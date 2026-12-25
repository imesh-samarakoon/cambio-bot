"""Play many games at once, batching each agent's decisions across games.

Every loop advances every unfinished game by one decision; decisions are grouped by the agent
in that seat, so a neural agent runs one forward pass per loop for all its pending decisions.
"""

from __future__ import annotations

from cambio.agents.base import Agent
from cambio.game import Game


def play(games: list[Game], seats: list[list[Agent]]) -> None:
    """Run every game to the end. ``seats[g][p]`` is the agent playing seat p of game g. An
    agent with a ``bind`` method is handed the games first (a searcher needs the state); one
    with ``history`` true gets views with the public move history."""
    for agent in {id(a): a for row in seats for a in row}.values():
        if hasattr(agent, "bind"):
            agent.bind(games)
    live = [i for i, g in enumerate(games) if not g.over]
    while live:
        groups: dict[int, tuple[Agent, list[int]]] = {}
        for gi in live:
            agent = seats[gi][games[gi].actor]
            entry = groups.get(id(agent))
            if entry is None:
                groups[id(agent)] = entry = (agent, [])
            entry[1].append(gi)
        for agent, gis in groups.values():
            hist = getattr(agent, "history", False)   # agents that read the move history
            views = [games[gi].view(games[gi].actor, hist) for gi in gis]
            ctx = [(gi, games[gi].actor) for gi in gis]
            for gi, a in zip(gis, agent.act_batch(views, ctx), strict=True):
                games[gi].step(a)
        live = [gi for gi in live if not games[gi].over]
