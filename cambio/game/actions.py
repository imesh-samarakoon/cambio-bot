"""The action space: one fixed list of discrete actions, the same for every phase and table size.

Which actions are legal depends on the phase (``Game.legal_actions``). A slot action names a
card position *relative to the actor*: seat 0 is you, seat 1 the next player clockwise, and
so on, so one network plays every seat and every table size.

What a slot action means per phase:
  HOLD          swap the held card into your slot
  PEEK_OWN      look at your slot              PEEK_OTHER   look at an opponent's slot
  SWAP_OWN      blind switch: your card        SWAP_OTHER   ... with this opponent card
  KING_OWN      look at your slot              KING_OTHER   look at an opponent's slot
  SNAP          slam this card                 SNAP_GIVE    give this card of yours
  FORGET        forget the card at this position (memory full; see Game memory)
"""

from __future__ import annotations

# 8 since 2026-12-29 (was 6; the 2-8 player card predictor). Slot actions are seat-major, so
# seats 0-5 keep their indices; ``model.fit_seats`` widens a 6-seat checkpoint on load.
MAX_SEATS = 8
# The table sizes trained and measured at by default (2026-12-26: 1v1 only; 4 players only from
# 2026-12-25). The engine and the network still handle 2 to MAX_SEATS.
TABLE_SIZES = (2,)
MAX_SLOTS = 8

DRAW_DECK = 0
DRAW_DISCARD = 1
CALL_CAMBIO = 2
DISCARD = 3  # discard the held card (and use its power, if any)
PASS = 4  # skip a power, decline a slam, decline the king's swap
CONFIRM = 5  # do the king's swap
SLOT_BASE = 6
N_ACTIONS = SLOT_BASE + MAX_SEATS * MAX_SLOTS

NAMES = ["draw_deck", "draw_discard", "call_cambio", "discard", "pass", "confirm"]


def slot_action(rel_seat: int, slot: int) -> int:
    return SLOT_BASE + rel_seat * MAX_SLOTS + slot


def decode_slot(action: int) -> tuple[int, int]:
    return divmod(action - SLOT_BASE, MAX_SLOTS)


def name(action: int) -> str:
    if action < SLOT_BASE:
        return NAMES[action]
    seat, slot = decode_slot(action)
    return f"slot(seat+{seat},{slot})"
