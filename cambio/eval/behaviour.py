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


# --- the slam check (ROADMAP 3.21): what a player does with its slam windows -------------------
#
# ``slam_check`` watches one player (rotating seats) against a field and reads every SNAP window
# it is offered against the true game: did it slam a card it knew (its own, or with
# ``snap_others`` an opponent's), slam blind (a card it did not know: right or wrong), or pass,
# and did it pass while knowing a match (a missed slam)? It also takes the edge case of slamming
# your own known match that is worth nothing or less (a red king, a joker): shedding it does not
# lower your total, so it pays only when an opponent knows it too and, with ``snap_others``,
# would slam it and give you a worse card. P(slam it) by whether an opponent knows that card.


@dataclass
class SlamRecords:
    games: int = 0
    windows: int = 0
    known_own: int = 0        # slammed its own card that it knew matched
    known_opp: int = 0        # slammed an opponent's card that it knew matched
    blind_own: int = 0        # slammed its own card it did not know
    blind_opp: int = 0        # slammed an opponent's card it did not know
    blind_right: int = 0      # blind slams that matched
    wrong_known: int = 0      # slammed a card it knew did not match (should not happen)
    missed: int = 0           # passed while it knew a slammable match
    # the edge case: (value of its known matching own card, an opponent knows it, slammed it)
    low: list[tuple[int, bool, bool]] = field(default_factory=list)

    def per_game(self, k: str) -> float:
        return getattr(self, k) / max(self.games, 1)


class SlamWatcher(Agent):
    """Plays as ``inner`` does; reads its SNAP windows against the true game (``slam_check``)."""

    def __init__(self, inner: Agent, rules: Rules):
        self.inner, self.rules = inner, rules
        self.name = getattr(inner, "name", "agent")
        self.rec = SlamRecords()
        self.games = None

    @property
    def history(self) -> bool:
        return getattr(self.inner, "history", False)

    def bind(self, games) -> None:
        self.games = games
        if hasattr(self.inner, "bind"):
            self.inner.bind(games)

    def act_batch(self, views: list[View], ctx) -> list[int]:
        acts = self.inner.act_batch(views, ctx)   # the games are still as the views saw them
        for v, (gi, p), a in zip(views, ctx, acts, strict=True):
            if v.phase == Phase.SNAP:
                self._note(self.games[gi], int(p), a)
        return acts

    def _note(self, g: Game, p: int, a: int) -> None:
        r, key, mem = self.rec, g.snap_key, g.mem[p]
        r.windows += 1
        legal = set(g.legal_actions())
        matches = [(o, s) for (o, s), c in mem.items()
                   if self.rules.snap_key(c) == key and g.hands[o][s] == c
                   and A.slot_action((o - p) % g.n, s) in legal]
        target = g._abs(a, p) if a != A.PASS else None
        for o, s in matches:   # the edge case: its own known match, worth nothing or less
            c = g.hands[o][s]
            if o == p and self.rules.value(c) <= 0:
                opp_knows = any((p, s) in g.mem[q] for q in range(g.n) if q != p)
                r.low.append((self.rules.value(c), opp_knows, target == (o, s)))
        if target is None:
            r.missed += bool(matches)
            return
        o, s = target
        right = self.rules.snap_key(g.hands[o][s]) == key
        if (o, s) in mem:
            if right:
                r.known_own += o == p
                r.known_opp += o != p
            else:
                r.wrong_known += 1
        else:
            r.blind_own += o == p
            r.blind_opp += o != p
            r.blind_right += right


def slam_check(agent: Agent, opponent: Agent, rules: Rules, sizes=A.TABLE_SIZES,
               games_per_size: int = 1000, seed: int = 30_000) -> SlamRecords:
    w = SlamWatcher(agent, rules)
    for n in sizes:
        games, seats = [], []
        for i in range(games_per_size):
            c = i % n
            games.append(Game(rules, n, seed=seed + 1000 * n + i))
            seats.append([w if p == c else opponent for p in range(n)])
        play(games, seats)
        w.rec.games += games_per_size
    return w.rec


def low_table(rec: SlamRecords) -> dict[tuple[int, bool], tuple[float, int]]:
    """P(slam its own known match worth <= 0), by (its value, does an opponent know it)."""
    out = {}
    for key in sorted({(v, k) for v, k, _ in rec.low}):
        xs = [slammed for v, k, slammed in rec.low if (v, k) == key]
        out[key] = (sum(xs) / len(xs), len(xs))
    return out


def format_slams(name: str, rec: SlamRecords) -> str:
    blind = rec.blind_own + rec.blind_opp
    pg = rec.per_game
    lines = [f"{name}: {rec.games} games, per game:",
             f"  slam windows {pg('windows'):.2f}   slams of a card it knew: own "
             f"{pg('known_own'):.2f}, opponent's {pg('known_opp'):.2f}   missed (passed "
             f"knowing a match) {pg('missed'):.2f}",
             f"  blind slams: own {pg('blind_own'):.2f}, opponent's {pg('blind_opp'):.2f}"
             + (f", right {rec.blind_right / blind:.0%}" if blind else "")
             + (f"   slammed a card it knew did not match {pg('wrong_known'):.2f}"
                if rec.wrong_known else "")]
    table = low_table(rec)
    if table:
        lines.append("  its own known match worth <= 0 (slam it only if an opponent knows it):")
        for (v, k), (p, m) in table.items():
            what = {-1: "red king", 0: "joker"}.get(v, f"value {v}")
            knows = "knows" if k else "does not know"
            lines.append(f"    {what:<9} opponent {knows:<13}  P(slam) {p:6.1%} ({m} windows)")
    return "\n".join(lines)
