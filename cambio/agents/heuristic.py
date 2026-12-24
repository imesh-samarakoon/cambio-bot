"""A hand-written player: the yardstick a learned agent must beat at every table size.

It plays the obvious strategy: keep low cards, replace known high ones, use powers to learn
its own unknown cards, slam what it remembers, and call Cambio when its estimated total is low.
"""

from __future__ import annotations

from cambio.agents.base import Agent
from cambio.game import actions as A
from cambio.game.engine import Phase, View
from cambio.game.rules import Rules

UNKNOWN_EST = 5.0  # rough expected value of an unseen card


class HeuristicAgent(Agent):
    name = "heuristic"

    def __init__(self, rules: Rules, call_threshold: float = 6.0):
        self.rules = rules
        self.call_threshold = call_threshold

    # ------------------------------------------------------------ helpers
    def _val(self, card: int) -> int:
        return self.rules.value(card)

    def _own(self, v: View):
        known, unknown = {}, []
        for s, occ in enumerate(v.occupied[0]):
            if occ:
                if (0, s) in v.memory:
                    known[s] = self._val(v.memory[(0, s)])
                else:
                    unknown.append(s)
        return known, unknown

    def _estimate(self, v: View) -> float:
        known, unknown = self._own(v)
        return sum(known.values()) + UNKNOWN_EST * len(unknown)

    def _others(self, v: View, legal: set[int]):
        """Opponent slot actions in ``legal``, split into known (with value) and unknown."""
        known, unknown = [], []
        for a in legal:
            if a < A.SLOT_BASE:
                continue
            rs, s = A.decode_slot(a)
            if rs == 0:
                continue
            if (rs, s) in v.memory:
                known.append((self._val(v.memory[(rs, s)]), a))
            else:
                unknown.append(a)
        return sorted(known), unknown

    # ------------------------------------------------------------ policy
    def act(self, v: View) -> int:
        legal = set(v.legal)
        if len(legal) == 1:
            return next(iter(legal))
        ph = v.phase
        known, unknown = self._own(v)
        worst = max(known.items(), key=lambda kv: kv[1], default=(None, -99))

        if ph == Phase.TURN_START:
            if A.CALL_CAMBIO in legal and self._estimate(v) <= self.call_threshold:
                return A.CALL_CAMBIO
            if A.DRAW_DISCARD in legal and v.discard_top >= 0:
                top = self._val(v.discard_top)
                if top <= 2 or (top < worst[1] - 2):
                    return A.DRAW_DISCARD
            return A.DRAW_DECK if A.DRAW_DECK in legal else A.DRAW_DISCARD

        if ph == Phase.HOLD:
            h = self._val(v.held)
            if worst[0] is not None and h < worst[1]:
                return A.slot_action(0, worst[0])
            if unknown and (h <= 4 or v.held_from_discard):
                return A.slot_action(0, unknown[0])
            if A.DISCARD in legal and not v.held_from_discard:
                return A.DISCARD
            if unknown:
                return A.slot_action(0, unknown[0])
            return A.DISCARD

        if ph in (Phase.PEEK_OWN, Phase.KING_OWN):
            if unknown:
                return A.slot_action(0, unknown[0])
            if ph == Phase.KING_OWN and worst[0] is not None:
                return A.slot_action(0, worst[0])
            return A.PASS

        if ph in (Phase.PEEK_OTHER, Phase.KING_OTHER):
            kn, unk = self._others(v, legal)
            if unk:
                return min(unk)  # the next player's cards first
            return kn[0][1] if (kn and ph == Phase.KING_OTHER) else A.PASS

        if ph == Phase.KING_DECIDE:
            mine = v.memory.get(v.selected) if v.selected else None
            # the opponent card we just saw is the most recently learned non-own entry
            theirs = [c for (rs, _), c in v.memory.items() if rs != 0]
            if mine is not None and theirs and A.CONFIRM in legal:
                best = min(self._val(c) for c in theirs)
                if best < self._val(mine):
                    return A.CONFIRM
            return A.PASS

        if ph == Phase.SWAP_OWN:
            kn, _ = self._others(v, {a for a in range(A.N_ACTIONS)})
            if worst[0] is not None and A.slot_action(0, worst[0]) in legal:
                target = kn[0][0] if kn else UNKNOWN_EST
                if worst[1] > target + 1:
                    return A.slot_action(0, worst[0])
            return A.PASS

        if ph == Phase.SWAP_OTHER:
            kn, unk = self._others(v, legal)
            if kn and (not unk or kn[0][0] < UNKNOWN_EST):
                return kn[0][1]
            return unk[0] if unk else A.PASS

        if ph == Phase.SNAP:
            top_key = None
            for (rs, s), c in v.memory.items():
                a = A.slot_action(rs, s)
                if a in legal and self._matches(c, v) and (rs == 0 or top_key is None):
                    top_key = a
            return top_key if top_key is not None else A.PASS

        if ph == Phase.SNAP_GIVE:
            if worst[0] is not None:
                return A.slot_action(0, worst[0])
            return min(legal)

        if ph == Phase.FORGET:
            # drop opponents' cards first, then own cards nearest the average value
            def keep_score(a):
                rs, s = A.decode_slot(a)
                pending = v.pending and v.pending[0] == (rs, s)
                c = v.pending[1] if pending else v.memory[(rs, s)]
                return (0 if rs else 1, abs(self._val(c) - UNKNOWN_EST))

            return min(legal, key=keep_score)

        return min(legal)

    def _matches(self, card: int, v: View) -> bool:
        return v.discard_top >= 0 and self.rules.snap_key(card) == self.rules.snap_key(
            v.discard_top
        )
