"""Cards: ids, ranks, colours, and the classes an observation shows.

A card is an int. Ids 0..51 are the standard deck (``rank = id // 4 + 1``, ``suit = id % 4``;
suits 0,1 are red (hearts, diamonds), 2,3 black (clubs, spades)). Ids 52 and up are jokers.
Multiple decks repeat the ids (a 2-deck shoe holds two copies of each id).

Rank 0 is the joker; 1 is the ace; 11/12/13 are J/Q/K.

A card's *class* is what a player can tell apart and what matters for play: its rank, plus
the colour for kings (red and black kings score differently and only black kings have a power).
"""

from __future__ import annotations

JOKER = 0
ACE, JACK, QUEEN, KING = 1, 11, 12, 13
N_RANKS = 14  # joker + A..K

RED_SUITS = (0, 1)
SUIT_NAMES = "HDCS"
RANK_NAMES = {0: "Jk", 1: "A", 11: "J", 12: "Q", 13: "K"}

# Card classes: 0 joker, 1..12 = A..Q, 13 black king, 14 red king.
N_CLASSES = 15
BLACK_KING_CLASS = 13
RED_KING_CLASS = 14


def rank(card: int) -> int:
    return JOKER if card >= 52 else card // 4 + 1


def is_red(card: int) -> bool:
    return card < 52 and card % 4 in RED_SUITS


def card_class(card: int) -> int:
    r = rank(card)
    if r == KING:
        return RED_KING_CLASS if is_red(card) else BLACK_KING_CLASS
    return r


def class_rank(cls: int) -> int:
    return KING if cls >= BLACK_KING_CLASS else cls


def name(card: int) -> str:
    if card < 0:
        return "??"
    r = rank(card)
    if r == JOKER:
        return "Jk"
    return f"{RANK_NAMES.get(r, str(r))}{SUIT_NAMES[card % 4]}"


def make_deck(num_decks: int, jokers_per_deck: int) -> list[int]:
    deck: list[int] = []
    for _ in range(num_decks):
        deck.extend(range(52))
        deck.extend(52 + j for j in range(jokers_per_deck))
    return deck
