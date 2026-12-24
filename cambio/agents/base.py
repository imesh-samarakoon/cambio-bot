"""The agent interface: act on a batch of Views (what each deciding player may know)."""

from __future__ import annotations

import random

from cambio.game.engine import View


class Agent:
    name = "agent"

    def act_batch(self, views: list[View], ctx: list[tuple[int, int]]) -> list[int]:
        """One legal action per view. ``ctx[i]`` is ``(game_index, seat)``, for recorders."""
        return [self.act(v) for v in views]

    def act(self, view: View) -> int:
        raise NotImplementedError


class RandomAgent(Agent):
    """Uniform over legal actions, except it never calls Cambio before round 3 (else games
    end at once and say nothing)."""

    name = "random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, v: View) -> int:
        legal = list(v.legal)
        if len(legal) > 1 and 2 in legal and v.turn < 3 * v.n_players:
            legal.remove(2)
        return self.rng.choice(legal)
