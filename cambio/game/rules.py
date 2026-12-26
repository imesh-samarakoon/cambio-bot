"""Every rule of the game the engine plays, as one frozen dataclass.

The engine (``engine.py``) reads rules only from a ``Rules``; nothing else in the repo knows
them. Presets live in ``presets/*.yml`` (``standard`` is the house ruleset in docs/rules.md);
``load_rules("standard", snap_others=True)`` loads one with overrides, so a variant is a
config change, never a code change.

Card keys in YAML: ``joker``, ``A``, ``2``..``10``, ``J``, ``Q``, ``K_black``, ``K_red``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import yaml

from cambio.game import cards

POWERS = ("peek_own", "peek_other", "blind_swap", "look_swap")
PRESETS = Path(__file__).parent / "presets"

_KEY_TO_CLASS = {"joker": 0, "A": 1, "J": 11, "Q": 12, "K_black": 13, "K_red": 14}
_KEY_TO_CLASS.update({str(n): n for n in range(2, 11)})


def class_of_key(key) -> int:
    key = str(key)
    if key not in _KEY_TO_CLASS:
        raise ValueError(f"unknown card key {key!r}; use one of {sorted(_KEY_TO_CLASS)}")
    return _KEY_TO_CLASS[key]


@dataclass(frozen=True)
class Rules:
    # Deck and deal
    num_decks: int = 1
    jokers_per_deck: int = 2
    hand_size: int = 4
    initial_peek: int = 2  # each player looks at this many of their own cards (slots 0..k-1)
    max_hand: int = 8  # slots per player; a penalty card past this is not dealt
    # Scoring: value per card class (cards.N_CLASSES entries)
    values: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, -1)
    # Powers, by card class, triggered when a card drawn from the deck is discarded
    powers: dict[int, str] = field(default_factory=dict)
    powers_optional: bool = True
    powers_from_discard_draw: bool = False  # a taken discard re-discarded (allow_draw_discard)
    # Drawing
    allow_draw_discard: bool = False  # variant: may you take the top discard instead?
    # Snapping (slamming a matching card onto the discard pile, out of turn)
    snap: bool = True
    snap_match: str = "rank"  # "rank" or "value"
    snap_others: bool = False  # may you slam an opponent's card (then give them one of yours)?
    # who reacts first to a slam window: False, random; True, players who know a matching card of
    # their own go before players who would slam someone else's (random within each group)
    snap_owner_first: bool = False
    snap_chain: bool = False  # after a correct slam, may another card be slammed on it?
    snap_prompt: str = "known"  # "known": only asked when you remember a match; "all": always
    wrong_snap_penalty: int = 1
    wrong_snap_reveals: bool = True  # a wrong slam shows the card to everyone
    # Calling Cambio
    cambio_min_rounds: int = 1  # full rounds played before anyone may call
    lock_caller: bool = False  # the caller's cards can't be swapped by others' powers
    tie: str = "split"  # "split": tied winners share; "caller_loses": the caller never wins a tie
    max_turns_per_player: int = 40  # the game is scored as it stands after this many

    def __post_init__(self):
        if len(self.values) != cards.N_CLASSES:
            raise ValueError(f"values needs {cards.N_CLASSES} entries")
        for cls, power in self.powers.items():
            if power not in POWERS:
                raise ValueError(f"unknown power {power!r} for class {cls}; one of {POWERS}")
        if self.snap_match not in ("rank", "value"):
            raise ValueError("snap_match must be 'rank' or 'value'")
        if self.snap_prompt not in ("known", "all"):
            raise ValueError("snap_prompt must be 'known' or 'all'")
        if self.tie not in ("split", "caller_loses"):
            raise ValueError("tie must be 'split' or 'caller_loses'")
        if not 0 <= self.initial_peek <= self.hand_size <= self.max_hand:
            raise ValueError("need 0 <= initial_peek <= hand_size <= max_hand")

    def value(self, card: int) -> int:
        return self.values[cards.card_class(card)]

    def power(self, card: int) -> str | None:
        return self.powers.get(cards.card_class(card))

    def snap_key(self, card: int) -> int:
        """Two cards match for a slam when their keys are equal."""
        return cards.rank(card) if self.snap_match == "rank" else self.value(card)

    def with_(self, **overrides) -> Rules:
        return replace(self, **overrides)


def _from_mapping(raw: dict) -> dict:
    out = dict(raw)
    if "values" in out:
        vals = list(Rules().values)
        for key, v in out["values"].items():
            vals[class_of_key(key)] = int(v)
        out["values"] = tuple(vals)
    if "powers" in out:
        out["powers"] = {class_of_key(k): v for k, v in (out["powers"] or {}).items()}
    known = {f.name for f in fields(Rules)}
    unknown = set(out) - known
    if unknown:
        raise ValueError(f"unknown rule(s): {sorted(unknown)}")
    return out


def load_rules(preset: str | Path = "standard", **overrides) -> Rules:
    path = Path(preset)
    if not path.suffix:
        path = PRESETS / f"{preset}.yml"
    raw = yaml.safe_load(path.read_text()) or {}
    merged = _from_mapping(raw)
    merged.update(_from_mapping(overrides))
    return Rules(**merged)


def rules_to_dict(rules: Rules) -> dict:
    """JSON-safe: card classes as integers, so ``rules_from_dict`` rebuilds the same Rules."""
    d = {f.name: getattr(rules, f.name) for f in fields(Rules)}
    d["values"] = list(rules.values)
    d["powers"] = {str(k): v for k, v in rules.powers.items()}
    return d


def rules_from_dict(d: dict) -> Rules:
    d = dict(d)
    d["values"] = tuple(d["values"])
    d["powers"] = {int(k): v for k, v in d["powers"].items()}
    return Rules(**d)
