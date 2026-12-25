"""Behaviour checks (ROADMAP 3.12): does a player value a card it could slam later?

A known card is worth less than its points suggest while copies of its rank are still to be
played: when one is discarded, its owner slams it and sheds it. Once every other copy has been
played, that chance is gone and the card is only its points. A player that has learned this
should give up a high known card more readily when no copies are left.

``keep_check`` watches one player (rotating seats) against a field. At every HOLD decision where
it knows its whole hand (else putting the drawn card on an unknown card competes, and that is
likelier early, when most copies are still to come) and holds a card drawn from the deck that is
lower than its highest card (a unique highest), it records whether it put the drawn card in that
card's place, and how many copies of that card's rank (by the rules' slam match) have not yet
been played (in the full deck, less the discard pile and the card itself). ``keep_table`` groups
the decisions by the high card's value and the drawn card's value, so the card values are held
fixed while the copies left vary.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from cambio.agents.base import Agent
from cambio.env.runner import play
from cambio.game import Game, Rules, cards
from cambio.game import actions as A
from cambio.game.engine import Phase, View


@dataclass
class KeepRecords:
    n: list[int] = field(default_factory=list)
    high: list[int] = field(default_factory=list)       # value of its highest known own card
    drawn: list[int] = field(default_factory=list)      # value of the card it drew
    left: list[int] = field(default_factory=list)       # copies of the high card's rank unplayed
    replaced: list[bool] = field(default_factory=list)  # did the drawn card take its place?
    round: list[int] = field(default_factory=list)      # the game's round (turns / players)

    def __len__(self) -> int:
        return len(self.n)


class KeepWatcher(Agent):
    """Plays as ``inner`` does; records the HOLD decisions ``keep_check`` describes."""

    def __init__(self, inner: Agent, rules: Rules):
        self.inner, self.rules = inner, rules
        self.name = getattr(inner, "name", "agent")
        self.rec = KeepRecords()
        deck = cards.make_deck(rules.num_decks, rules.jokers_per_deck)
        self._copies = Counter(rules.snap_key(c) for c in deck)
        self._key_of_class = {cards.card_class(c): rules.snap_key(c) for c in deck}

    @property
    def history(self) -> bool:
        return getattr(self.inner, "history", False)

    def bind(self, games) -> None:
        if hasattr(self.inner, "bind"):
            self.inner.bind(games)

    def act_batch(self, views: list[View], ctx) -> list[int]:
        acts = self.inner.act_batch(views, ctx)
        for v, a in zip(views, acts, strict=True):
            self._note(v, a)
        return acts

    def _note(self, v: View, a: int) -> None:
        if v.phase != Phase.HOLD or v.held < 0 or v.held_from_discard:
            return
        own = [(self.rules.value(c), s, c) for (rs, s), c in v.memory.items()
               if rs == 0 and v.occupied[0][s]]
        if not own or len(own) < sum(v.occupied[0]):
            return  # it knows its whole hand: no unknown card to put the drawn one on instead
        own.sort(reverse=True)
        high, slot, card = own[0]
        drawn = self.rules.value(v.held)
        if drawn >= high or (len(own) > 1 and own[1][0] == high):
            return
        key = self.rules.snap_key(card)
        played = sum(n for k, n in enumerate(v.discard_counts) if self._key_of_class[k] == key)
        r = self.rec
        r.n.append(v.n_players)
        r.high.append(high)
        r.drawn.append(drawn)
        r.left.append(self._copies[key] - played - 1)
        r.replaced.append(a == A.slot_action(0, slot))
        r.round.append(v.turn // v.n_players)


def keep_check(agent: Agent, opponent: Agent, rules: Rules, sizes=A.TABLE_SIZES,
               games_per_size: int = 1000, seed: int = 20_000) -> KeepRecords:
    w = KeepWatcher(agent, rules)
    for n in sizes:
        games, seats = [], []
        for i in range(games_per_size):
            c = i % n
            games.append(Game(rules, n, seed=seed + 1000 * n + i))
            seats.append([w if p == c else opponent for p in range(n)])
        play(games, seats)
    return w.rec


def keep_table(rec: KeepRecords, highs=((10,), (9,), (7, 8)),
               drawn_bins=((0, 2), (3, 5), (6, 9))) -> list[dict]:
    """P(replace the high card) by copies left, in cells of the same high and drawn values.
    ``adjusted``: the copies-left rates averaged over the cells, each cell weighted by its
    decisions over all copies-left columns (so a column is not moved by which cells it has)."""
    rows = []
    max_left = max(rec.left, default=0)
    for hv in highs:
        for lo, hi in drawn_bins:
            cell = [i for i in range(len(rec)) if rec.high[i] in hv and lo <= rec.drawn[i] <= hi]
            if not cell:
                continue
            row = {"high": hv, "drawn": (lo, hi), "decisions": len(cell), "by_left": {}}
            for k in range(max_left + 1):
                idx = [i for i in cell if rec.left[i] == k]
                if idx:
                    row["by_left"][k] = (sum(rec.replaced[i] for i in idx) / len(idx), len(idx))
            rows.append(row)
    return rows


def adjusted(rows: list[dict]) -> dict[int, float]:
    """Each copies-left column's rate, standardized to the cells' overall mix of decisions."""
    out = {}
    lefts = sorted({k for r in rows for k in r["by_left"]})
    for k in lefts:
        num = den = 0.0
        for r in rows:
            if k in r["by_left"]:
                num += r["decisions"] * r["by_left"][k][0]
                den += r["decisions"]
        out[k] = num / den if den else float("nan")
    return out


ROUNDS = ((0, 3), (4, 6), (7, 10**6))


def by_round(rec: KeepRecords, rounds=ROUNDS) -> dict[tuple[int, int], dict[int, float]]:
    """The standardized rates within bands of game rounds: copies left fall as a game goes on,
    and so does the time left to slam, so compare copies left at the same stage."""
    out = {}
    for lo, hi in rounds:
        sub = KeepRecords()
        for i in range(len(rec)):
            if lo <= rec.round[i] <= hi:
                for k in sub.__dict__:
                    getattr(sub, k).append(getattr(rec, k)[i])
        if len(sub):
            out[(lo, hi)] = adjusted(keep_table(sub))
    return out


def format_keep(name: str, rec: KeepRecords) -> str:
    rows = keep_table(rec)
    lefts = sorted({k for r in rows for k in r["by_left"]})
    head = "  high  drawn  decisions  " + "  ".join(f"{k} left (n)".rjust(14) for k in lefts)
    lines = [f"{name}: {len(rec)} decisions (knew its hand, drew a lower card than its highest)",
             "  P(replace the high card) by copies of its rank not yet played", head]
    for r in rows:
        hv = "/".join(map(str, r["high"]))
        cells = []
        for k in lefts:
            if k in r["by_left"]:
                p, m = r["by_left"][k]
                cells.append(f"{p:6.1%} ({m:5d})".rjust(14))
            else:
                cells.append("".rjust(14))
        lines.append(f"  {hv:>5}  {r['drawn'][0]}-{r['drawn'][1]:<3} {r['decisions']:>9}  "
                     + "  ".join(cells))
    adj = adjusted(rows)
    lines.append("  standardized over the cells: "
                 + ", ".join(f"{k} left {v:.1%}" for k, v in adj.items()))
    for (lo, hi), rates in by_round(rec).items():
        band = f"rounds {lo}-{hi}" if hi < 10**6 else f"rounds {lo}+"
        lines.append(f"  {band:<12} " + ", ".join(f"{k} left {v:.1%}" for k, v in rates.items()))
    return "\n".join(lines)
