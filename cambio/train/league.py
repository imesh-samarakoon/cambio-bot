"""The opponent pool (ROADMAP 3.3): past snapshots of the learner, and of its exploiter.

Each entry keeps how the learner has fared against it in league games, as ``x``: the learner's
chance of beating one of its seats head to head (a smoothed estimate; 0.5 until it has played).
In a league game the learner takes one seat against a field of the snapshot; with win share
``s`` at a table of ``n``, each of the other seats has ``(1 - s) / (n - 1)`` on average, so
``x = s / (s + (1 - s) / (n - 1))`` (0.5 at parity, whatever the table size).

Prioritized fictitious self-play (Vinyals et al. 2019) picks an opponent with weight
``(1 - x) ** pfsp``: the snapshots that beat the learner most get the most games. ``pfsp`` 0 is
uniform over the pool, the old behaviour.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


def head_to_head(share: float, n: int) -> float:
    """The learner's chance of beating one opponent seat, from its win share at a table of n."""
    other = (1.0 - share) / (n - 1)
    return share / (share + other) if share + other > 0 else 0.5


@dataclass
class Entry:
    id: str                 # "main@120", "exploiter@200"
    weights: dict
    x: float = 0.5          # the learner's head-to-head chance against it (smoothed)
    games: int = 0          # league games the learner has played against it


@dataclass
class League:
    size: int = 20
    pfsp: float = 0.0
    ema: float = 0.2        # weight of one batch of league games in x
    entries: list[Entry] = field(default_factory=list)

    def add(self, id: str, weights: dict) -> None:
        """A new snapshot; the oldest leaves once the pool is full."""
        self.entries.append(Entry(id, weights))
        self.entries = self.entries[-self.size:]

    def weights(self) -> list[float]:
        if self.pfsp == 0.0:
            return [1.0] * len(self.entries)
        return [max(1.0 - e.x, 1e-3) ** self.pfsp for e in self.entries]

    def pick(self, rng: random.Random) -> Entry | None:
        if not self.entries:
            return None
        if self.pfsp == 0.0:
            return rng.choice(self.entries)
        return rng.choices(self.entries, self.weights())[0]

    def record(self, id: str, x: float, games: int) -> None:
        """Fold in one batch of league games against ``id`` (the learner's mean head-to-head x)."""
        for e in self.entries:
            if e.id == id and games:
                a = self.ema if e.games else 1.0
                e.x = (1 - a) * e.x + a * x
                e.games += games

    def summary(self) -> dict:
        """For metrics: the pool's mean x (by how often each is picked) and its hardest entry's."""
        if not self.entries:
            return {}
        w = self.weights()
        total = sum(w)
        mean = sum(wi * e.x for wi, e in zip(w, self.entries, strict=True)) / total
        return {"league_x": round(mean, 3),
                "league_x_min": round(min(e.x for e in self.entries), 3),
                "league_hardest": min(self.entries, key=lambda e: e.x).id}
