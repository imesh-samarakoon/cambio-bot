"""Table-size curriculum (ROADMAP 3.2): sample table sizes by how far each is behind.

Every in-training evaluation scores the learner at each table size against the same field
(relative win rate, 1.0 = parity, at every size). A size's standing is its smoothed log relative
win rate; its gap is how far that falls short of the best size's. Games then pick table sizes
with probability

    (1 - strength) / K  +  strength * gap_n / sum(gap)

so the size furthest behind gets the most games, and the floor ``(1 - strength) / K`` keeps every
size in play (none is neglected, and a size that catches up is still trained). ``strength`` 0 is
uniform sampling; so is any state where no size is behind (before the first evaluation, or when
all are level).
"""

from __future__ import annotations

import math


class SizeCurriculum:
    def __init__(self, sizes, strength: float = 0.0, ema: float = 0.3):
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"size_curriculum must be in [0, 1], got {strength}")
        if not 0.0 < ema <= 1.0:
            raise ValueError(f"curriculum_ema must be in (0, 1], got {ema}")
        self.sizes = list(sizes)
        self.strength = strength
        self.ema = ema
        self.level: dict[int, float] = {}   # smoothed log relative win rate per size

    def update(self, relative: dict[int, float]) -> None:
        """Fold in one evaluation's relative win rate per size (sizes not in it keep theirs)."""
        for n, rel in relative.items():
            if n not in self.sizes:
                continue
            x = math.log(max(rel, 1e-3))
            old = self.level.get(n, x)
            self.level[n] = (1 - self.ema) * old + self.ema * x

    def gaps(self) -> dict[int, float]:
        """How far each size's level is below the best size's (0 for the best, and for sizes not
        yet evaluated)."""
        if not self.level:
            return {n: 0.0 for n in self.sizes}
        best = max(self.level.values())
        return {n: best - self.level[n] if n in self.level else 0.0 for n in self.sizes}

    def weights(self) -> list[float]:
        """Sampling weight per size, in ``sizes`` order; sums to 1."""
        k = len(self.sizes)
        g = self.gaps()
        total = sum(g.values())
        if self.strength == 0.0 or total <= 0.0:
            return [1.0 / k] * k
        return [(1 - self.strength) / k + self.strength * g[n] / total for n in self.sizes]
