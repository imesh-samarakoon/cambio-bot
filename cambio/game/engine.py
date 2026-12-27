"""The reference Cambio engine: the one implementation of the rules (docs/rules.md).

Every decision, including out-of-turn ones (slams, choosing what to forget), is a step taken by
``game.actor``. Loop: ``while not game.over: game.step(policy(game.view(game.actor)))``.

Knowledge. A player's *memory* maps card positions ``(owner, slot)`` to the card they know is
there. It is exact: a player learns a card by seeing it (initial peek, a power, a card they
placed, a card shown to all) and, because every movement of face-down cards is public, a known
card's entry follows it when cards are swapped; it is dropped when the card leaves or is
replaced unseen. With ``memory=None`` memory is unbounded (perfect recall). With a capacity
``k``, a player who learns a new card while already holding ``k`` entries must choose one to
forget (phase FORGET), the new card included: so a capped agent decides what is worth keeping.
Capacity is per seat, so capped and uncapped agents can share a table.

Randomness comes only from ``self.rng`` (seeded), so a seed replays a game exactly.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from enum import IntEnum

from cambio.game import actions as A
from cambio.game import cards
from cambio.game.rules import Rules


class Phase(IntEnum):
    TURN_START = 0
    HOLD = 1
    PEEK_OWN = 2
    PEEK_OTHER = 3
    SWAP_OWN = 4
    SWAP_OTHER = 5
    KING_OWN = 6
    KING_OTHER = 7
    KING_DECIDE = 8
    SNAP = 9
    SNAP_GIVE = 10
    FORGET = 11
    OVER = 12


N_PHASES = len(Phase)
# Power steps where PASS is withdrawn when powers are mandatory (rules.powers_optional=False).
_MANDATORY = (
    Phase.PEEK_OWN, Phase.PEEK_OTHER, Phase.SWAP_OWN, Phase.SWAP_OTHER,
    Phase.KING_OWN, Phase.KING_OTHER,
)
# Public move history (ROADMAP 3.11): what each seat did on its last turns, and how and when
# each slot got its card. All of it is public (everyone sees the moves), so a memory cap does not
# apply to it. The game keeps each seat's last MAX_HIST_TURNS turns; a network reads as many of
# them as its config's ``history`` says (encode.hist_turns).
MAX_HIST_TURNS = 8
TURN_FEATURES = ("deck", "discard", "call", "kept", "threw_drawn", "thrown_value", "peek_own",
                 "peek_other", "blind_swap", "king", "king_swapped")
_TF = {k: i for i, k in enumerate(TURN_FEATURES)}
SLOT_HOW = ("dealt", "kept_deck", "from_discard", "power", "given", "penalty")
_HOW = {k: i for i, k in enumerate(SLOT_HOW)}

_POWER_PHASE = {
    "peek_own": Phase.PEEK_OWN,
    "peek_other": Phase.PEEK_OTHER,
    "blind_swap": Phase.SWAP_OWN,
    "look_swap": Phase.KING_OWN,
}


@dataclass(frozen=True)
class View:
    """Everything one player may know at this moment; positions are relative seats.

    ``memory`` maps ``(rel_seat, slot) -> card``. ``occupied[rel_seat][slot]`` says whether a
    card is there (visible on the table). ``held`` is the card in your hand (or -1).
    ``selected`` is the position you chose in an earlier step of a multi-step power (your own
    card, for a switch or a king). ``looked`` is the opponent card a king let you look at, while
    you decide whether to swap (phase KING_DECIDE).
    ``pending`` is the new card you are deciding whether to keep (phase FORGET).
    """

    me: int
    n_players: int
    phase: Phase
    is_my_turn: bool
    held: int
    held_from_discard: bool
    discard_top: int
    discard_counts: tuple[int, ...]  # cards per class now in the discard pile
    deck_size: int
    occupied: tuple[tuple[bool, ...], ...]
    memory: dict
    locked_seat: int  # relative seat of the Cambio caller if their cards are locked, else -1
    caller_seat: int  # relative seat of the Cambio caller, or -1
    turn: int
    selected: tuple[int, int] | None
    looked: tuple[int, int] | None
    pending: tuple[tuple[int, int], int] | None
    legal: tuple[int, ...]
    memory_cap: int | None
    max_turns: int
    # public move history, by relative seat (3.11): each seat's last MAX_HIST_TURNS turns, newest
    # first (each a tuple over TURN_FEATURES); the turn each slot's card arrived and how
    # (an index into SLOT_HOW); the turn of each seat's last slam and last missed slam (-1: none);
    # which seats have looked at each card since it arrived there (per slot, a tuple of relative
    # seats' flags).
    # Empty unless the view was asked for them (``Game.view(p, history=True)``).
    recent: tuple = ()
    slot_since: tuple = ()
    slot_how: tuple = ()
    last_slam: tuple = ()
    last_miss: tuple = ()
    slot_seen: tuple = ()


class Game:
    def __init__(
        self,
        rules: Rules,
        n_players: int,
        seed: int | None = None,
        memory: int | None | list[int | None] = None,
        record: bool = False,
        ask_always: tuple[int, ...] = (),
    ):
        if not 2 <= n_players <= A.MAX_SEATS:
            raise ValueError(f"n_players must be 2..{A.MAX_SEATS}")
        if rules.max_hand > A.MAX_SLOTS:
            raise ValueError(f"rules.max_hand must be <= {A.MAX_SLOTS}")
        self.rules = rules
        self.n = n_players
        self.rng = random.Random(seed)
        self.cap = list(memory) if isinstance(memory, list | tuple) else [memory] * n_players
        if len(self.cap) != n_players:
            raise ValueError("one memory capacity per seat")
        self.log: list | None = [] if record else None
        # seats offered every slam window whatever the rules' snap_prompt (a human at the table,
        # 3.22: being asked must give nothing away)
        self.ask_always = frozenset(ask_always)

        self.deck = cards.make_deck(rules.num_decks, rules.jokers_per_deck)
        needed = n_players * rules.hand_size + 2
        if len(self.deck) < needed:
            raise ValueError("deck too small for this many players")
        self.rng.shuffle(self.deck)
        self.discard: list[int] = []
        self.discard_counts = [0] * cards.N_CLASSES
        self.hands = [[-1] * rules.max_hand for _ in range(n_players)]
        self.mem: list[dict] = [{} for _ in range(n_players)]
        self.forget_queue: list[tuple[int, int, int, int]] = []
        self._resume: tuple[Phase, int] | None = None

        self.current = 0
        self.turns = 0
        self.caller = -1
        self.held = -1
        self.held_from_discard = False
        self.sel: tuple[int, int] | None = None
        self.sel2: tuple[int, int] | None = None
        self.snap_queue: list[int] = []
        self.snap_key = None
        self.give_to: tuple[int, int] | None = None
        self.recent = [deque(maxlen=MAX_HIST_TURNS) for _ in range(n_players)]
        self._turn = [0.0] * len(TURN_FEATURES)
        self.slot_since = [[0] * rules.max_hand for _ in range(n_players)]
        self.slot_how = [[0] * rules.max_hand for _ in range(n_players)]
        # who has looked at each card since it arrived where it is: a bitmask of seats. Public
        # (the table sees who lifts which card, never its value); it follows the card when cards
        # move, as memory does, but unlike memory a cap never takes a bit away
        self.seen = [[0] * rules.max_hand for _ in range(n_players)]
        self.last_slam = [-1] * n_players
        self.last_miss = [-1] * n_players
        self.scores: list[int] | None = None
        self.shares: list[float] | None = None

        for p in range(n_players):
            for s in range(rules.hand_size):
                self.hands[p][s] = self.deck.pop()
        self._to_discard(self.deck.pop())
        self.phase = Phase.TURN_START
        self.actor = 0
        for p in range(n_players):
            for s in range(rules.initial_peek):
                self._learn(p, p, s, self.hands[p][s])
        self._start_turn()
        self._check_forget()

    # ---------------------------------------------------------------- public API
    @property
    def over(self) -> bool:
        return self.phase == Phase.OVER

    def rel(self, owner: int, viewer: int) -> int:
        return (owner - viewer) % self.n

    def legal_actions(self) -> list[int]:
        out = self._legal()
        if (
            not self.rules.powers_optional
            and self.phase in _MANDATORY
            and len(out) > 1
            and out[0] == A.PASS
        ):
            out = out[1:]
        return out

    def _legal(self) -> list[int]:
        ph, p, r = self.phase, self.actor, self.rules
        if ph == Phase.TURN_START:
            out = []
            if self.deck or len(self.discard) > 1:
                out.append(A.DRAW_DECK)
            if r.allow_draw_discard and self.discard:
                out.append(A.DRAW_DISCARD)
            if self.caller < 0 and self.turns >= r.cambio_min_rounds * self.n:
                out.append(A.CALL_CAMBIO)
            return out
        if ph == Phase.HOLD:
            return [A.DISCARD] + self._own_slots(p)
        if ph in (Phase.PEEK_OWN, Phase.KING_OWN):
            return [A.PASS] + self._own_slots(p)
        if ph == Phase.SWAP_OWN:
            return [A.PASS] + (self._own_slots(p) if self._other_slots(p, swappable=True) else [])
        if ph == Phase.PEEK_OTHER:
            return [A.PASS] + self._other_slots(p, swappable=False)
        if ph == Phase.SWAP_OTHER:
            return [A.PASS] + self._other_slots(p, swappable=True)
        if ph == Phase.KING_OTHER:
            return [A.PASS] + self._other_slots(p, swappable=False)
        if ph == Phase.KING_DECIDE:
            o, _ = self.sel2
            can_swap = not (self.rules.lock_caller and o == self.caller)
            return [A.PASS, A.CONFIRM] if can_swap else [A.PASS]
        if ph == Phase.SNAP:
            out = [A.PASS] + self._own_slots(p)
            if r.snap_others:
                out += self._other_slots(p, swappable=True)
            return out
        if ph == Phase.SNAP_GIVE:
            return self._own_slots(p)
        if ph == Phase.FORGET:
            obs, o, s, _ = self.forget_queue[0]
            keys = list(self.mem[obs]) + [(o, s)]
            return [A.slot_action(self.rel(ko, obs), ks) for ko, ks in keys]
        return []

    def step(self, action: int) -> None:
        if self.phase == Phase.OVER:
            raise RuntimeError("game is over")
        if self.log is not None:
            self.log.append((self.turns, self.actor, int(self.phase), action))
        p, ph, cur, turns, hfd = self.actor, self.phase, self.current, self.turns, \
            self.held_from_discard
        before = [list(h) for h in self.hands] if ph in _MOVES_CARDS else None
        _HANDLERS[ph](self, action)
        self._history(p, ph, action, cur, turns, hfd, before)
        self._check_forget()

    def _history(self, p, ph, a, cur, turns, hfd, before) -> None:
        """Note the public side of one step: the turn's moves, slams, and which slots changed."""
        f = self._turn
        if ph == Phase.TURN_START:
            f[_TF[{A.DRAW_DECK: "deck", A.DRAW_DISCARD: "discard"}.get(a, "call")]] = 1.0
        elif ph == Phase.HOLD:
            f[_TF["threw_drawn" if a == A.DISCARD else "kept"]] = 1.0
            if self.discard:
                f[_TF["thrown_value"]] = self.rules.value(self.discard[-1]) / 10
        elif a != A.PASS and ph in _TURN_POWER:
            f[_TF[_TURN_POWER[ph]]] = 1.0
        elif ph == Phase.KING_DECIDE and a == A.CONFIRM:
            f[_TF["king_swapped"]] = 1.0
        elif ph == Phase.SNAP and a != A.PASS:
            o, s = self._abs(a, p)
            hit = before[o][s] >= 0 and self.hands[o][s] < 0
            (self.last_slam if hit else self.last_miss)[p] = turns
        if before is not None and a not in (A.PASS, A.DISCARD):
            how = _MOVES_CARDS[ph]
            if ph == Phase.HOLD and hfd:
                how = "from_discard"
            for o in range(self.n):
                for s, c in enumerate(self.hands[o]):
                    if c >= 0 and c != before[o][s]:
                        self.slot_since[o][s] = turns
                        self.slot_how[o][s] = _HOW[how]
        if self.turns != turns:  # the turn ended: it joins that seat's recent turns
            self.recent[cur].appendleft(tuple(f))
            self._turn = [0.0] * len(TURN_FEATURES)

    def view(self, p: int, history: bool = False) -> View:
        """What p may know now; ``history`` adds the public move history (3.11), for agents
        that read it (it costs a little per view, so only on request)."""
        n = self.n
        occ = tuple(
            tuple(c >= 0 for c in self.hands[(p + rs) % n]) for rs in range(n)
        )
        mem = {(self.rel(o, p), s): c for (o, s), c in self.mem[p].items()}
        sel = looked = None
        if self.actor == p and self.sel is not None:
            sel = (self.rel(self.sel[0], p), self.sel[1])
        if self.actor == p and self.phase == Phase.KING_DECIDE:
            looked = (self.rel(self.sel2[0], p), self.sel2[1])
        pending = None
        if self.phase == Phase.FORGET and self.forget_queue[0][0] == p:
            _, o, s, c = self.forget_queue[0]
            pending = ((self.rel(o, p), s), c)
        held_visible = self.held >= 0 and (self.current == p or self.held_from_discard)
        return View(
            me=p,
            n_players=n,
            phase=self.phase,
            is_my_turn=self.current == p,
            held=self.held if held_visible else -1,
            held_from_discard=self.held_from_discard,
            discard_top=self.discard[-1] if self.discard else -1,
            discard_counts=tuple(self.discard_counts),
            deck_size=len(self.deck),
            occupied=occ,
            memory=mem,
            locked_seat=self.rel(self.caller, p) if self.rules.lock_caller and self.caller >= 0
            else -1,
            caller_seat=self.rel(self.caller, p) if self.caller >= 0 else -1,
            turn=self.turns,
            selected=sel,
            looked=looked,
            pending=pending,
            legal=tuple(self.legal_actions()) if self.actor == p else (),
            memory_cap=self.cap[p],
            max_turns=self.rules.max_turns_per_player * n,
            **(self._public_history(p) if history else {}),
        )

    def _public_history(self, p: int) -> dict:
        order = [(p + rs) % self.n for rs in range(self.n)]
        return {"recent": tuple(tuple(self.recent[o]) for o in order),
                "slot_since": tuple(tuple(self.slot_since[o]) for o in order),
                "slot_how": tuple(tuple(self.slot_how[o]) for o in order),
                "last_slam": tuple(self.last_slam[o] for o in order),
                "last_miss": tuple(self.last_miss[o] for o in order),
                "slot_seen": tuple(tuple(tuple(bool(m >> q & 1) for q in order)
                                         for m in self.seen[o]) for o in order)}

    def hand_value(self, p: int) -> int:
        return sum(self.rules.value(c) for c in self.hands[p] if c >= 0)

    # ---------------------------------------------------------------- helpers
    def _own_slots(self, p: int) -> list[int]:
        return [A.SLOT_BASE + s for s, c in enumerate(self.hands[p]) if c >= 0]

    def _other_slots(self, p: int, swappable: bool) -> list[int]:
        out = []
        for rs in range(1, self.n):
            o = (p + rs) % self.n
            if swappable and self.rules.lock_caller and o == self.caller:
                continue
            base = A.SLOT_BASE + rs * A.MAX_SLOTS
            out.extend(base + s for s, c in enumerate(self.hands[o]) if c >= 0)
        return out

    def _abs(self, action: int, viewer: int) -> tuple[int, int]:
        rs, s = A.decode_slot(action)
        return (viewer + rs) % self.n, s

    def _to_discard(self, card: int) -> None:
        self.discard.append(card)
        self.discard_counts[cards.card_class(card)] += 1

    def _draw(self) -> int:
        if not self.deck and len(self.discard) > 1:
            top = self.discard.pop()
            self.deck = self.discard
            self.rng.shuffle(self.deck)
            self.discard = []
            self.discard_counts = [0] * cards.N_CLASSES
            self._to_discard(top)
        return self.deck.pop() if self.deck else -1

    def _learn(self, obs: int, owner: int, slot: int, card: int) -> None:
        self.seen[owner][slot] |= 1 << obs
        m, cap = self.mem[obs], self.cap[obs]
        if (owner, slot) in m or cap is None or len(m) < cap:
            m[(owner, slot)] = card
        elif cap > 0:
            self.forget_queue.append((obs, owner, slot, card))

    def _learn_all(self, owner: int, slot: int, card: int) -> None:
        for obs in range(self.n):
            self._learn(obs, owner, slot, card)

    def _unknown(self, owner: int, slot: int) -> None:
        """The card at (owner, slot) left or was replaced unseen: everyone's entry goes."""
        key = (owner, slot)
        for m in self.mem:
            m.pop(key, None)
        self.seen[owner][slot] = 0

    def _move(self, a: tuple[int, int], b: tuple[int, int]) -> None:
        """Swap the cards at a and b (b may be empty); known entries follow their cards."""
        (ao, as_), (bo, bs) = a, b
        self.hands[ao][as_], self.hands[bo][bs] = self.hands[bo][bs], self.hands[ao][as_]
        self.seen[ao][as_], self.seen[bo][bs] = self.seen[bo][bs], self.seen[ao][as_]
        for m in self.mem:
            ca, cb = m.pop(a, None), m.pop(b, None)
            if ca is not None:
                m[b] = ca
            if cb is not None:
                m[a] = cb

    def _deal_penalty(self, p: int) -> None:
        for _ in range(self.rules.wrong_snap_penalty):
            hand = self.hands[p]
            if -1 not in hand:
                return
            card = self._draw()
            if card < 0:
                return
            hand[hand.index(-1)] = card

    def _check_forget(self) -> None:
        if self.phase == Phase.OVER:
            self.forget_queue.clear()
            return
        while self.forget_queue:
            obs, o, s, c = self.forget_queue[0]
            m = self.mem[obs]
            if (o, s) in m or len(m) < self.cap[obs]:
                m[(o, s)] = c
                self.forget_queue.pop(0)
                continue
            if self.phase != Phase.FORGET:
                self._resume = (self.phase, self.actor)
                self.phase = Phase.FORGET
            self.actor = obs
            return
        if self.phase == Phase.FORGET:
            self.phase, self.actor = self._resume
            self._resume = None

    # ---------------------------------------------------------------- turn flow
    def _start_turn(self) -> None:
        self.held, self.sel, self.sel2 = -1, None, None
        if self.caller >= 0 and self.current == self.caller:
            return self._end()
        if self.turns >= self.rules.max_turns_per_player * self.n:
            return self._end()
        self.phase, self.actor = Phase.TURN_START, self.current
        if not self.legal_actions():
            self._end()

    def _end_action(self) -> None:
        """The turn's main action is done: open a slam window on the discard, then pass on."""
        self.held, self.sel, self.sel2 = -1, None, None
        if self.rules.snap and self.discard:
            self._open_snap()
        else:
            self._finish_turn()

    def _open_snap(self) -> None:
        self.snap_key = self.rules.snap_key(self.discard[-1])
        order = list(range(self.n))
        self.rng.shuffle(order)  # who reacts first is luck
        if self.rules.snap_owner_first:  # ... except that an owner who knows its match goes first
            order.sort(key=lambda p: not self._knows_own_match(p))  # stable: random within groups
        self.snap_queue = order
        self._next_snap()

    def _knows_own_match(self, p: int) -> bool:
        return any(o == p and self.rules.snap_key(c) == self.snap_key
                   for (o, _s), c in self.mem[p].items())

    def _could_snap(self, p: int) -> bool:
        if not any(c >= 0 for c in self.hands[p]) and not self.rules.snap_others:
            return False
        if self.rules.snap_prompt == "all" or p in self.ask_always:
            return True
        for (o, _s), c in self.mem[p].items():
            if self.rules.snap_key(c) != self.snap_key:
                continue
            if o == p or (
                self.rules.snap_others and not (self.rules.lock_caller and o == self.caller)
            ):
                return True
        return False

    def _next_snap(self) -> None:
        while self.snap_queue:
            p = self.snap_queue.pop(0)
            if self._could_snap(p):
                self.phase, self.actor = Phase.SNAP, p
                return
        self._finish_turn()

    def _finish_turn(self) -> None:
        self.turns += 1
        self.current = (self.current + 1) % self.n
        self._start_turn()

    def _end(self) -> None:
        self.phase, self.actor = Phase.OVER, -1
        self.scores = [self.hand_value(p) for p in range(self.n)]
        best = min(self.scores)
        winners = [p for p in range(self.n) if self.scores[p] == best]
        if self.rules.tie == "caller_loses" and self.caller in winners and len(winners) > 1:
            winners.remove(self.caller)
        self.shares = [1 / len(winners) if p in winners else 0.0 for p in range(self.n)]

    # ---------------------------------------------------------------- phase handlers
    def _on_turn_start(self, a: int) -> None:
        if a == A.DRAW_DECK:
            self.held, self.held_from_discard = self._draw(), False
            self.phase = Phase.HOLD
        elif a == A.DRAW_DISCARD:
            self.held = self.discard.pop()
            self.discard_counts[cards.card_class(self.held)] -= 1
            self.held_from_discard = True
            self.phase = Phase.HOLD
        elif a == A.CALL_CAMBIO:
            self.caller = self.actor
            self._finish_turn()
        else:
            raise ValueError(f"illegal action {A.name(a)} at turn start")

    def _on_hold(self, a: int) -> None:
        p, held = self.actor, self.held
        if a == A.DISCARD:
            self._to_discard(held)
            power = self.rules.power(held)
            if self.held_from_discard and not self.rules.powers_from_discard_draw:
                power = None
            self.held = -1
            if power is None:
                return self._end_action()
            self.phase = _POWER_PHASE[power]
            return
        o, s = self._abs(a, p)
        if o != p or self.hands[p][s] < 0:
            raise ValueError("swap into one of your own cards")
        old = self.hands[p][s]
        self._unknown(p, s)
        self.hands[p][s] = held
        self._to_discard(old)
        self.held = -1
        if self.held_from_discard:
            self._learn_all(p, s, held)
        else:
            self._learn(p, p, s, held)
        self._end_action()

    def _on_peek(self, a: int) -> None:
        if a != A.PASS:
            o, s = self._abs(a, self.actor)
            self._learn(self.actor, o, s, self.hands[o][s])
        self._end_action()

    def _on_swap_own(self, a: int) -> None:
        if a == A.PASS:
            return self._end_action()
        self.sel = self._abs(a, self.actor)
        self.phase = Phase.SWAP_OTHER

    def _on_swap_other(self, a: int) -> None:
        if a != A.PASS:
            self._move(self.sel, self._abs(a, self.actor))
        self._end_action()

    def _on_king_own(self, a: int) -> None:
        if a == A.PASS:
            return self._end_action()
        self.sel = o, s = self._abs(a, self.actor)
        self.phase = Phase.KING_OTHER
        self._learn(self.actor, o, s, self.hands[o][s])

    def _on_king_other(self, a: int) -> None:
        if a == A.PASS:
            return self._end_action()
        self.sel2 = o, s = self._abs(a, self.actor)
        self.phase = Phase.KING_DECIDE
        self._learn(self.actor, o, s, self.hands[o][s])

    def _on_king_decide(self, a: int) -> None:
        if a == A.CONFIRM:
            self._move(self.sel, self.sel2)
        self._end_action()

    def _on_snap(self, a: int) -> None:
        p = self.actor
        if a == A.PASS:
            return self._next_snap()
        o, s = self._abs(a, p)
        card = self.hands[o][s]
        if self.rules.snap_key(card) == self.snap_key:
            self.hands[o][s] = -1
            self._unknown(o, s)
            self._to_discard(card)
            self.snap_queue = []
            if o != p and any(c >= 0 for c in self.hands[p]):
                self.give_to = (o, s)
                self.phase = Phase.SNAP_GIVE
                return
            return self._after_snap()
        if self.rules.wrong_snap_reveals:
            self._learn_all(o, s, card)
        self._deal_penalty(p)
        self._next_snap()

    def _on_snap_give(self, a: int) -> None:
        self._move(self._abs(a, self.actor), self.give_to)
        self.give_to = None
        self._after_snap()

    def _after_snap(self) -> None:
        if self.rules.snap_chain:
            self._open_snap()
        else:
            self._finish_turn()

    def _on_forget(self, a: int) -> None:
        obs, o, s, c = self.forget_queue.pop(0)
        key = self._abs(a, obs)
        if key != (o, s):
            del self.mem[obs][key]
            self.mem[obs][(o, s)] = c


# steps that can put a card in a slot, and what that says about how it got there
_MOVES_CARDS = {Phase.HOLD: "kept_deck", Phase.SWAP_OTHER: "power", Phase.KING_DECIDE: "power",
                Phase.SNAP_GIVE: "given", Phase.SNAP: "penalty"}
_TURN_POWER = {Phase.PEEK_OWN: "peek_own", Phase.PEEK_OTHER: "peek_other",
               Phase.SWAP_OTHER: "blind_swap", Phase.KING_OTHER: "king"}

_HANDLERS = {
    Phase.TURN_START: Game._on_turn_start,
    Phase.HOLD: Game._on_hold,
    Phase.PEEK_OWN: Game._on_peek,
    Phase.PEEK_OTHER: Game._on_peek,
    Phase.SWAP_OWN: Game._on_swap_own,
    Phase.SWAP_OTHER: Game._on_swap_other,
    Phase.KING_OWN: Game._on_king_own,
    Phase.KING_OTHER: Game._on_king_other,
    Phase.KING_DECIDE: Game._on_king_decide,
    Phase.SNAP: Game._on_snap,
    Phase.SNAP_GIVE: Game._on_snap_give,
    Phase.FORGET: Game._on_forget,
}
