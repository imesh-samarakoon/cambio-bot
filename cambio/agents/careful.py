"""A careful hand-written player: what a thoughtful human does, written down.

Where ``HeuristicAgent`` uses fixed guesses, this one counts, tracks and values knowledge:

- **Know your hand.** While it has unknown cards, a drawn card goes into an unknown slot (or is
  discarded for a power that looks at one: 7, 8, black king), so it learns its hand fast. A
  known card is worth more than its value suggests: whenever anyone discards a card of the same
  rank, it slams it and sheds it. This one rule (``know_bonus``) took it from 1.6x to 2.4x the
  heuristic's win rate; it is what the base model had found on its own (docs/experiments.md).
- **Shed cards on purpose.** A drawn card of the same rank as a remembered own card is
  discarded and the own copy slammed; a swapped-out card with a remembered twin brings the twin
  down too.
- **Card counting.** The expected value of a card it has not seen is the mean of the cards
  still unaccounted for: the full deck less the discard pile (when it may see it), every card it
  remembers, and the card in its hand.
- **Opponent tracking.** Each opponent's total is estimated the same way (remembered cards +
  the expected value per unknown card): peeks and switches go to the leader.
- **Calling** when its estimated total is at most a threshold that depends on table size
  (``CALL_MAX``).
- **Powers.** Peeks at the leader's unknown cards, blind-swaps its worst card for the lowest
  card it knows of (or an unknown one, when its worst is high enough), and with a black king
  swaps only for a lower card (``View.looked`` says which one it saw).
- **Slams** shed a remembered matching card, except a red king (-1 is worth keeping).
"""

from __future__ import annotations

from cambio.agents.base import Agent
from cambio.game import actions as A
from cambio.game import cards
from cambio.game.engine import Phase, View
from cambio.game.rules import Rules

# Call when the estimated own total is at most CALL_MAX[n]. Tuned by grid search against a field
# of heuristics and a field of the base model (docs/experiments.md): lower thresholds at bigger
# tables. Requiring a lead over the best opponent's estimate made no measurable difference
# (opponents' unknown cards keep their estimates high), so call_lead defaults to 0.
# 7 and 8 (2026-12-29, when tables went to 8): the 5-6 value carried over, not tuned.
CALL_MAX = {2: 4.0, 3: 4.0, 4: 4.0, 5: 3.0, 6: 3.0, 7: 3.0, 8: 3.0}


class CarefulAgent(Agent):
    name = "careful"

    def __init__(self, rules: Rules, call_max: float | None = None,
                 call_lead: float = 0.0, swap_gain: float = 0.5,
                 blind_gain: float = 2.0, slam_odds: float = 0.8, know_bonus: float = 8.0,
                 discard_counts: bool = True):
        self.rules = rules
        self.call_max = call_max
        self.call_lead = call_lead
        self.swap_gain = swap_gain  # least expected saving to keep a drawn card
        self.blind_gain = blind_gain  # least expected saving for a blind switch
        self.slam_odds = slam_odds  # chance a discard-to-slam sheds the card (nobody slams first)
        self.know_bonus = know_bonus  # worth of turning an unknown own card into a known one
        self.discard_counts = discard_counts
        deck = cards.make_deck(rules.num_decks, rules.jokers_per_deck)
        self._full = [0] * cards.N_CLASSES
        for c in deck:
            self._full[cards.card_class(c)] += 1

    # ------------------------------------------------------------ estimates
    def _val(self, card: int) -> int:
        return self.rules.value(card)

    def _ev(self, v: View) -> float:
        """Mean value of the cards this player cannot account for."""
        left = list(self._full)
        if self.discard_counts:
            for cls, k in enumerate(v.discard_counts):
                left[cls] -= k
        elif v.discard_top >= 0:
            left[cards.card_class(v.discard_top)] -= 1
        for c in v.memory.values():
            left[cards.card_class(c)] -= 1
        if v.held >= 0:
            left[cards.card_class(v.held)] -= 1
        total = sum(max(k, 0) for k in left)
        if total <= 0:
            return 5.0
        return sum(max(k, 0) * self.rules.values[cls] for cls, k in enumerate(left)) / total

    def _seat(self, v: View, rs: int, ev: float):
        """(estimated total, known {slot: value}, unknown [slots]) for relative seat rs."""
        known, unknown = {}, []
        for s, occ in enumerate(v.occupied[rs]):
            if occ:
                if (rs, s) in v.memory:
                    known[s] = self._val(v.memory[(rs, s)])
                else:
                    unknown.append(s)
        return sum(known.values()) + ev * len(unknown), known, unknown

    def _opponents(self, v: View, ev: float) -> list[tuple[float, int]]:
        """(estimate, rel seat) for every opponent, lowest (the leader) first."""
        return sorted((self._seat(v, rs, ev)[0], rs) for rs in range(1, v.n_players))

    def _thresholds(self, n: int) -> tuple[float, float]:
        cm = self.call_max if self.call_max is not None else CALL_MAX[n]
        return cm, self.call_lead

    def _target(self, v: View, legal: set[int], ev: float, give: float):
        """The opponent card to take in a switch where we give a card worth ``give``:
        (action, expected value of the card taken) maximising the saving, ties to the leader,
        or None if nothing saves at least ``blind_gain``."""
        order = {rs: i for i, (_, rs) in enumerate(self._opponents(v, ev))}
        best, best_key = None, None
        for a in legal:
            if a < A.SLOT_BASE:
                continue
            rs, s = A.decode_slot(a)
            if rs == 0:
                continue
            val = self._val(v.memory[(rs, s)]) if (rs, s) in v.memory else ev
            key = (give - val, -order.get(rs, 9), (rs, s) in v.memory)
            if best_key is None or key > best_key:
                best, best_key = (a, val), key
        if best is None or give - best[1] < self.blind_gain:
            return None
        return best

    # ------------------------------------------------------------ policy
    def act(self, v: View) -> int:
        legal = set(v.legal)
        if len(legal) == 1:
            return next(iter(legal))
        a = self._policy(v, legal)
        if a in legal:
            return a
        # PASS where a power is mandatory (powers_optional: false): the first other option
        return min(legal - {A.PASS})

    def _policy(self, v: View, legal: set[int]) -> int:
        ph = v.phase
        ev = self._ev(v)
        mine, known, unknown = self._seat(v, 0, ev)
        worst = max(known.items(), key=lambda kv: kv[1], default=(None, -99))

        if ph == Phase.TURN_START:
            if A.CALL_CAMBIO in legal:
                cm, cl = self._thresholds(v.n_players)
                lead = self._opponents(v, ev)[0][0] - mine
                if mine <= cm and lead >= cl:
                    return A.CALL_CAMBIO
            if A.DRAW_DISCARD in legal and v.discard_top >= 0:
                top = self._val(v.discard_top)
                gain = max([worst[1] - top] + ([ev - top] if unknown else []))
                if gain >= self.swap_gain + 1:  # a deck draw is worth something too
                    return A.DRAW_DISCARD
            return A.DRAW_DECK if A.DRAW_DECK in legal else A.DRAW_DISCARD

        if ph == Phase.HOLD:
            h = self._val(v.held)
            # a swapped-out card lands face up: if we remember its twin, we slam the twin too
            options = [(val - h + self._twin_bonus(v, known, s), A.slot_action(0, s))
                       for s, val in known.items()]
            # an unknown slot also becomes a known card: slam fodder when anyone discards a match
            options += [(ev - h + self.know_bonus, A.slot_action(0, s)) for s in unknown]
            gain, slot = max(options, default=(-99, None))
            # discard-to-slam: a drawn card matching a remembered own card is discarded, then
            # the own copy slammed onto it, shedding a whole card (if nobody slams first)
            if A.DISCARD in legal and self.rules.snap and not v.held_from_discard:
                key = self.rules.snap_key(v.held)
                shed = [self._val(v.memory[(0, s)]) for s in known
                        if self.rules.snap_key(v.memory[(0, s)]) == key]
                if shed and max(shed) >= 0 and self.slam_odds * max(shed) >= gain:
                    return A.DISCARD
            # discarding is worth its power: one point, or the knowledge bonus when the power
            # lets us look at an unknown card of our own
            power = None if v.held_from_discard and not self.rules.powers_from_discard_draw \
                else self.rules.power(v.held)
            keep = self.swap_gain
            if power in ("peek_own", "look_swap") and unknown:
                keep += self.know_bonus
            elif power is not None:
                keep += 1
            if slot is not None and (gain >= keep or (v.held_from_discard and gain > 0)):
                return slot
            if A.DISCARD in legal:
                return A.DISCARD
            return slot if slot is not None else min(legal)

        if ph == Phase.PEEK_OWN:
            return A.slot_action(0, unknown[0]) if unknown else A.PASS

        if ph == Phase.PEEK_OTHER:
            for _, rs in self._opponents(v, ev):
                for s, occ in enumerate(v.occupied[rs]):
                    a = A.slot_action(rs, s)
                    if occ and (rs, s) not in v.memory and a in legal:
                        return a
            return A.PASS

        if ph == Phase.SWAP_OWN:
            if worst[0] is not None and A.slot_action(0, worst[0]) in legal and \
                    self._target(v, legal_others(v), ev, worst[1]):
                return A.slot_action(0, worst[0])
            return A.PASS

        if ph == Phase.SWAP_OTHER:
            give = self._val(v.memory[v.selected]) if v.selected in v.memory else ev
            t = self._target(v, legal, ev, give)
            return t[0] if t else A.PASS

        if ph == Phase.KING_OWN:
            if unknown:
                return A.slot_action(0, unknown[0])
            return A.slot_action(0, worst[0]) if worst[0] is not None else A.PASS

        if ph == Phase.KING_OTHER:
            give = self._val(v.memory[v.selected]) if v.selected in v.memory else ev
            # a known card that already beats ours is a sure swap; else look at the leader
            kn = [(self._val(v.memory[A.decode_slot(a)]), a) for a in legal
                  if a >= A.SLOT_BASE and A.decode_slot(a) in v.memory]
            if kn and min(kn)[0] < give - 1:
                return min(kn)[1]
            for _, rs in self._opponents(v, ev):
                for s, occ in enumerate(v.occupied[rs]):
                    a = A.slot_action(rs, s)
                    if occ and (rs, s) not in v.memory and a in legal:
                        return a
            return min(kn)[1] if kn else A.PASS

        if ph == Phase.KING_DECIDE:
            mine_c = v.memory.get(v.selected) if v.selected else None
            theirs = v.memory.get(v.looked) if v.looked else None
            if mine_c is not None and theirs is not None and A.CONFIRM in legal and \
                    self._val(theirs) < self._val(mine_c):
                return A.CONFIRM
            return A.PASS

        if ph == Phase.SNAP:
            mine_a, theirs_a = None, None
            for (rs, s), c in v.memory.items():
                a = A.slot_action(rs, s)
                if a not in legal or not self._matches(c, v):
                    continue
                if rs == 0 and self._val(c) >= 0:
                    mine_a = a
                elif rs != 0 and worst[1] > self._val(c):
                    theirs_a = a
            return mine_a if mine_a is not None else (theirs_a or A.PASS)

        if ph == Phase.SNAP_GIVE:
            if worst[0] is not None:
                return A.slot_action(0, worst[0])
            return min(legal)

        if ph == Phase.FORGET:
            # drop opponents' cards first (the leader's last), then own cards nearest the mean
            lead = {rs: i for i, (_, rs) in enumerate(self._opponents(v, ev))}

            def keep_score(a):
                rs, s = A.decode_slot(a)
                pending = v.pending and v.pending[0] == (rs, s)
                c = v.pending[1] if pending else v.memory[(rs, s)]
                if rs:
                    return (0, -lead.get(rs, 0), -abs(self._val(c) - ev))
                return (1, 0, abs(self._val(c) - ev))

            return min(legal, key=keep_score)

        return min(legal)

    def _twin_bonus(self, v: View, known: dict[int, int], slot: int) -> float:
        """Expected extra saving from slamming a remembered twin of the card at ``slot`` once
        it is discarded."""
        if not self.rules.snap:
            return 0.0
        key = self.rules.snap_key(v.memory[(0, slot)])
        twins = [val for s, val in known.items() if s != slot
                 and self.rules.snap_key(v.memory[(0, s)]) == key and val >= 0]
        return self.slam_odds * max(twins) if twins else 0.0

    def _matches(self, card: int, v: View) -> bool:
        return v.discard_top >= 0 and self.rules.snap_key(card) == self.rules.snap_key(
            v.discard_top
        )


def legal_others(v: View) -> set[int]:
    """Opponent slots a blind switch could take (as SWAP_OTHER would offer them)."""
    out = set()
    for rs in range(1, v.n_players):
        if rs == v.locked_seat:
            continue
        for s, occ in enumerate(v.occupied[rs]):
            if occ:
                out.add(A.slot_action(rs, s))
    return out
