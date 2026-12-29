"""A player's View as arrays for the network: one token per card position, one global vector.

Encoding reads only a ``View`` (what that player may know), never the Game, so no hidden
information can leak into a policy. The network is feed-forward over this encoding: everything
a player remembers is in ``View.memory`` (the engine's explicit, possibly capped memory), so a
memory cap binds the network too. ``discard_counts=False`` hides the discard pile's contents
below the top card, for agents that should not count cards for free.

Slot tokens are laid out ``[rel_seat, slot]`` -> index ``rel_seat * MAX_SLOTS + slot``, the same
order as the slot actions, so slot token i scores action ``SLOT_BASE + i``.
"""

from __future__ import annotations

import numpy as np

from cambio.game import actions as A
from cambio.game import cards
from cambio.game.engine import MAX_HIST_TURNS, N_PHASES, SLOT_HOW, TURN_FEATURES, View

N_TOKENS = A.MAX_SEATS * A.MAX_SLOTS
_CLS = cards.N_CLASSES + 1  # + "unknown"/"none"

# slot token features
S_OCC, S_SEAT, S_CLS, S_VAL, S_LOCK, S_SEL, S_PEND = 0, 1, 2, 2 + _CLS, 3 + _CLS, 4 + _CLS, 5 + _CLS
S_LOOK = 6 + _CLS  # the opponent card a king showed (KING_DECIDE: swap it with S_SEL's card?)
SLOT_DIM = 7 + _CLS

# public move history (ROADMAP 3.11), only for a net built with history: extra columns after
# SLOT_DIM on every slot token. Per seat (on each of its tokens): its last ``turns`` turns,
# newest first, and how recently it slammed and missed a slam; per slot: how long its card has
# been there, in rounds (capped at H_AGE_ROUNDS), how it got there, and which seats have looked
# at it since (who knows this card, never what it is). The turns come first, so every offset
# after them depends on how many a network reads: ``HistLayout(turns)``.
H_TURNS = 0
HIST_TURNS_V1 = 3  # what ``history: true`` meant before the count was configurable (2026-12-26)


def hist_turns(history) -> int:
    """How many of each seat's last turns a net's config ``history`` asks for: false/0 none,
    true the original 3, an int that many (at most MAX_HIST_TURNS)."""
    if history is True:
        return HIST_TURNS_V1
    n = int(history or 0)
    if not 0 <= n <= MAX_HIST_TURNS:
        raise ValueError(f"history must be 0..{MAX_HIST_TURNS} turns, got {history!r}")
    return n


class HistLayout:
    """Where the history columns are, for a net that reads ``turns`` turns."""

    def __init__(self, turns: int, seats: int = A.MAX_SEATS):
        self.turns = turns
        self.slam = turns * len(TURN_FEATURES)
        self.age = self.slam + 2
        self.how = self.age + 1
        self.seen = self.how + len(SLOT_HOW)  # one flag per relative seat: looked at this card
        self.dim = self.seen + seats


def hist_dim(history) -> int:
    """Extra columns per slot token for a net's config ``history`` (0: none)."""
    n = hist_turns(history)
    return HistLayout(n).dim if history else 0


# the original 3-turn layout, kept for the names tests and older code use
_V1 = HistLayout(HIST_TURNS_V1)
H_SLAM, H_AGE, H_HOW, H_SEEN, HIST_DIM = _V1.slam, _V1.age, _V1.how, _V1.seen, _V1.dim
H_AGE_ROUNDS = 5.0
H_SLAM_ROUNDS = 3.0

# global features
def global_layout(seats: int = A.MAX_SEATS) -> dict[str, tuple[int, int]]:
    """name -> (offset, size) of each global feature block, for a table of at most ``seats``
    (a smaller ``seats``: an older checkpoint's layout; every seat-sized block grows at its end)."""
    out, off = {}, 0
    for name, size in [
        ("phase", N_PHASES), ("n", seats - 1), ("held", _CLS), ("held_pub", 1),
        ("top", _CLS), ("counts", cards.N_CLASSES), ("deck", 1), ("turn", 1), ("caller", seats),
        ("called", 1), ("my_turn", 1), ("ncards", seats), ("cap", 2),
    ]:
        out[name] = (off, size)
        off += size
    return out


_G = {k: off for k, (off, _) in global_layout().items()}
GLOBAL_DIM = sum(size for _, size in global_layout().values())

# copies of each class in one deck with two jokers, to normalise discard counts
_PER_DECK = np.array([2] + [4] * 12 + [2, 2], dtype=np.float32)


def _cls(card: int) -> int:
    return cards.N_CLASSES if card < 0 else cards.card_class(card)


def encode_into(
    v: View, slots: np.ndarray, glob: np.ndarray, mask: np.ndarray,
    values: tuple[int, ...], discard_counts: bool = True,
) -> None:
    """Write one view into preallocated rows (zeroed here). ``slots`` wider than SLOT_DIM gets
    the move history in its extra columns."""
    slots.fill(0)
    glob.fill(0)
    mask.fill(False)
    n = v.n_players
    for rs in range(n):
        occ = v.occupied[rs]
        base = rs * A.MAX_SLOTS
        for s in range(len(occ)):
            row = slots[base + s]
            row[S_SEAT] = 1
            if not occ[s]:
                continue
            row[S_OCC] = 1
            c = v.memory.get((rs, s), -1)
            row[S_CLS + _cls(c)] = 1
            if c >= 0:
                row[S_VAL] = values[cards.card_class(c)] / 10
            if rs == v.locked_seat:
                row[S_LOCK] = 1
    if v.selected is not None:
        slots[v.selected[0] * A.MAX_SLOTS + v.selected[1], S_SEL] = 1
    if v.looked is not None:
        slots[v.looked[0] * A.MAX_SLOTS + v.looked[1], S_LOOK] = 1
    if v.pending is not None:
        (rs, s), c = v.pending
        row = slots[rs * A.MAX_SLOTS + s]
        row[S_PEND] = 1
        row[S_CLS: S_CLS + _CLS] = 0
        row[S_CLS + _cls(c)] = 1
        row[S_VAL] = values[cards.card_class(c)] / 10

    glob[_G["phase"] + int(v.phase)] = 1
    glob[_G["n"] + n - 2] = 1
    glob[_G["held"] + _cls(v.held)] = 1
    glob[_G["held_pub"]] = float(v.held_from_discard and v.held >= 0)
    glob[_G["top"] + _cls(v.discard_top)] = 1
    if discard_counts:
        glob[_G["counts"]: _G["counts"] + cards.N_CLASSES] = (
            np.asarray(v.discard_counts, dtype=np.float32) / _PER_DECK
        )
    glob[_G["deck"]] = v.deck_size / 54
    glob[_G["turn"]] = v.turn / max(v.max_turns, 1)
    if v.caller_seat >= 0:
        glob[_G["caller"] + v.caller_seat] = 1
        glob[_G["called"]] = 1
    glob[_G["my_turn"]] = float(v.is_my_turn)
    for rs in range(n):
        glob[_G["ncards"] + rs] = sum(v.occupied[rs]) / A.MAX_SLOTS
    if v.memory_cap is None:
        glob[_G["cap"]] = 1
    else:
        glob[_G["cap"] + 1] = v.memory_cap / 10

    mask[list(v.legal)] = True
    if slots.shape[-1] > SLOT_DIM:
        _history_into(v, slots[:, SLOT_DIM:])


def _history_into(v: View, h: np.ndarray) -> None:
    n = v.n_players
    if not v.slot_since:
        raise ValueError("this view has no move history: build it with Game.view(p, history=True)")
    lay = _layout(h.shape[-1])
    nf = len(TURN_FEATURES)
    for rs in range(n):
        seat = np.zeros(lay.age, dtype=np.float32)
        for k, turn in enumerate(v.recent[rs][: lay.turns]):
            seat[H_TURNS + k * nf: H_TURNS + (k + 1) * nf] = turn
        for j, last in enumerate((v.last_slam[rs], v.last_miss[rs])):
            if last >= 0:
                seat[lay.slam + j] = max(0.0, 1 - (v.turn - last) / n / H_SLAM_ROUNDS)
        base = rs * A.MAX_SLOTS
        for s, occ in enumerate(v.occupied[rs]):
            if not occ:
                continue
            row = h[base + s]
            row[: lay.age] = seat
            row[lay.age] = min((v.turn - v.slot_since[rs][s]) / n / H_AGE_ROUNDS, 1.0)
            row[lay.how + v.slot_how[rs][s]] = 1
            row[lay.seen: lay.seen + n] = v.slot_seen[rs][s]


_LAYOUTS = {HistLayout(t).dim: HistLayout(t) for t in range(1, MAX_HIST_TURNS + 1)}


def _layout(width: int) -> HistLayout:
    """The layout whose history columns are ``width`` wide (each turn count has its own)."""
    return _LAYOUTS[width]


def truth(g, p: int, values) -> tuple[np.ndarray, np.ndarray]:
    """Training targets for the belief heads, from the true game (never an input): the class of
    the card at every position (-1: none), laid out as the slot tokens are, and every seat's
    hand total, by relative seat (0 where absent)."""
    classes = np.full(N_TOKENS, -1, dtype=np.int64)
    totals = np.zeros(A.MAX_SEATS, dtype=np.float32)
    for rs in range(g.n):
        hand = g.hands[(p + rs) % g.n]
        for s, c in enumerate(hand):
            if c >= 0:
                k = cards.card_class(c)
                classes[rs * A.MAX_SLOTS + s] = k
                totals[rs] += values[k]
    return classes, totals


def encode_batch(views: list[View], values, discard_counts: bool = True, history=False):
    """``history``: slot tokens carry the public move history too, as a net's config gives it
    (true: 3 turns, an int: that many; SLOT_DIM + hist_dim(history) wide)."""
    b = len(views)
    slots = np.zeros((b, N_TOKENS, SLOT_DIM + hist_dim(history)), dtype=np.float32)
    glob = np.zeros((b, GLOBAL_DIM), dtype=np.float32)
    mask = np.zeros((b, A.N_ACTIONS), dtype=bool)
    seats = np.zeros((b,), dtype=np.int64)
    for i, v in enumerate(views):
        encode_into(v, slots[i], glob[i], mask[i], values, discard_counts)
        seats[i] = v.n_players
    return slots, glob, mask, seats
