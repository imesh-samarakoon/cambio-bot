"""The engine against the rules (docs/rules.md): invariants over random play, then each rule."""

import random
from collections import Counter

import pytest

from cambio.game import Game, Phase, cards, load_rules
from cambio.game import actions as A

RULES = load_rules()
TAKE = RULES.with_(allow_draw_discard=True)  # the variant where the top discard may be taken


def card(rank_name: str, suit: str = "C") -> int:
    if rank_name == "Jk":
        return 52
    r = {"A": 1, "J": 11, "Q": 12, "K": 13}.get(rank_name) or int(rank_name)
    return (r - 1) * 4 + "HDCS".index(suit)


def rigged(n=2, hands=None, deck_top=(), discard_top=None, rules=RULES, memory=None):
    """A game whose hands, next deck cards (first drawn first) and discard top are set.

    Memory starts as the rules' initial peek of the rigged hands."""
    g = Game(rules, n, seed=0, memory=memory)
    full = Counter(cards.make_deck(rules.num_decks, rules.jokers_per_deck))
    if hands:
        for p, h in enumerate(hands):
            g.hands[p] = list(h) + [-1] * (rules.max_hand - len(h))
    used = Counter(c for h in g.hands for c in h if c >= 0)
    if discard_top is not None:
        used[discard_top] += 1
    used.update(deck_top)
    rest = list((full - used).elements())
    if discard_top is None:
        discard_top = rest.pop(0)
    g.deck = rest + list(reversed(deck_top))
    g.discard = [discard_top]
    g.discard_counts = [0] * cards.N_CLASSES
    for c in g.discard:
        g.discard_counts[cards.card_class(c)] += 1
    g.mem = [{} for _ in range(n)]
    for p in range(n):
        for s in range(rules.initial_peek):
            g.mem[p][(p, s)] = g.hands[p][s]
    return g


def all_cards(g):
    out = Counter(g.deck) + Counter(g.discard) + Counter(c for h in g.hands for c in h if c >= 0)
    if g.held >= 0:
        out[g.held] += 1
    return out


def check_invariants(g):
    assert all_cards(g) == Counter(cards.make_deck(g.rules.num_decks, g.rules.jokers_per_deck))
    for p in range(g.n):
        for (o, s), c in g.mem[p].items():
            assert g.hands[o][s] == c, "memory must be exact"
        if g.cap[p] is not None:
            assert len(g.mem[p]) <= g.cap[p]
    assert sum(g.discard_counts) == len(g.discard)


@pytest.mark.parametrize("memory", [None, 0, 2, [None, 3, 1, 5]])
@pytest.mark.parametrize("variant", [{}, {"allow_draw_discard": True, "snap_others": True,
                                         "snap_chain": True, "snap_prompt": "all",
                                         "lock_caller": True},
                                     {"powers_optional": False, "snap_match": "value"}])
def test_random_play_keeps_invariants(memory, variant):
    rules = RULES.with_(**variant) if variant else RULES
    for seed in range(60):
        n = 4 if isinstance(memory, list) else 2 + seed % 5
        g = Game(rules, n, seed=seed, memory=memory)
        rng = random.Random(seed)
        steps = 0
        while not g.over:
            legal = g.legal_actions()
            assert legal, f"no legal action in {g.phase!r}"
            g.step(rng.choice(legal))
            check_invariants(g)
            steps += 1
            assert steps < 20_000
        assert g.scores == [g.hand_value(p) for p in range(n)]
        assert abs(sum(g.shares) - 1) < 1e-9


def test_seed_replays_exactly():
    def play(seed):
        g = Game(RULES, 4, seed=seed, record=True)
        rng = random.Random(1)
        while not g.over:
            g.step(rng.choice(g.legal_actions()))
        return g.log, g.scores
    assert play(7) == play(7)
    assert play(7) != play(8)


def test_card_values():
    assert RULES.value(card("K", "H")) == -1 and RULES.value(card("K", "D")) == -1
    assert RULES.value(card("K", "S")) == 10 and RULES.value(card("K", "C")) == 10
    assert RULES.value(52) == 0 and RULES.value(card("A")) == 1
    assert RULES.value(card("7")) == 7 and RULES.value(card("10")) == 10
    assert RULES.value(card("J")) == 10 and RULES.value(card("Q")) == 10


def test_deal_and_initial_peek():
    g = Game(RULES, 3, seed=3)
    for p in range(3):
        assert sum(c >= 0 for c in g.hands[p]) == 4
        assert set(g.mem[p]) == {(p, 0), (p, 1)}
    assert len(g.discard) == 1
    assert g.legal_actions() == [A.DRAW_DECK]  # deck only; no Cambio in round one
    assert Game(TAKE, 3, seed=3).legal_actions() == [A.DRAW_DECK, A.DRAW_DISCARD]


def test_swap_puts_old_card_on_discard_without_power():
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")], [card("4")] * 4],
               deck_top=[card("A")])
    g.step(A.DRAW_DECK)
    assert g.phase == Phase.HOLD and g.view(0).held == card("A") and g.view(1).held == -1
    g.step(A.slot_action(0, 2))
    assert g.hands[0][2] == card("A") and g.discard[-1] == card("2")
    assert g.mem[0][(0, 2)] == card("A") and (0, 2) not in g.mem[1]
    assert g.current == 1 and g.phase == Phase.TURN_START  # no power from a swapped-out card


def test_taking_from_discard_is_public():
    g = rigged(hands=[[card("5")] * 4, [card("4")] * 4], discard_top=card("A"), rules=TAKE)
    g.step(A.DRAW_DISCARD)
    assert g.view(1).held == card("A")
    g.step(A.slot_action(0, 3))
    assert g.mem[1][(0, 3)] == card("A") and g.mem[0][(0, 3)] == card("A")


def test_discarding_a_discard_draw_has_no_power():
    g = rigged(hands=[[card("5")] * 4, [card("4")] * 4], discard_top=card("7"), rules=TAKE)
    g.step(A.DRAW_DISCARD)
    g.step(A.DISCARD)
    assert g.current == 1 and g.phase == Phase.TURN_START


def test_peek_own_and_spy():
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                      [card("4"), card("9"), card("J"), card("Q")]],
               deck_top=[card("7"), card("10")])
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    assert g.phase == Phase.PEEK_OWN
    g.step(A.slot_action(0, 3))
    assert g.mem[0][(0, 3)] == card("3")
    g.step(A.DRAW_DECK)  # player 1 draws the 10: spy
    g.step(A.DISCARD)
    assert g.phase == Phase.PEEK_OTHER
    assert A.slot_action(0, 0) not in g.legal_actions()
    g.step(A.slot_action(1, 2))  # seat +1 from player 1 is player 0
    assert g.mem[1][(0, 2)] == card("2")


def test_blind_switch_moves_knowledge_with_cards():
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                      [card("4"), card("9"), card("J"), card("Q")]],
               deck_top=[card("J", "H")])
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    assert g.phase == Phase.SWAP_OWN
    g.step(A.slot_action(0, 0))  # my 5 (known to me)
    g.step(A.slot_action(1, 1))  # ... for their 9 (known to them)
    assert g.hands[0][0] == card("9") and g.hands[1][1] == card("5")
    assert g.mem[0] == {(1, 1): card("5"), (0, 1): card("6")}  # I know where my 5 went
    assert g.mem[1][(0, 0)] == card("9")  # they know where their 9 went


def test_black_king_looks_at_two_then_may_swap():
    g = rigged(hands=[[card("5"), card("6"), card("Q"), card("3")],
                      [card("4"), card("9"), card("A"), card("Q")]],
               deck_top=[card("K", "S")])
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    assert g.phase == Phase.KING_OWN
    g.step(A.slot_action(0, 2))
    assert g.mem[0][(0, 2)] == card("Q") and g.phase == Phase.KING_OTHER
    g.step(A.slot_action(1, 2))
    assert g.mem[0][(1, 2)] == card("A") and g.phase == Phase.KING_DECIDE
    v = g.view(0)
    assert v.selected == (0, 2) and v.looked == (1, 2)  # which swap is on offer
    assert g.view(1).looked is None
    g.step(A.CONFIRM)
    assert g.hands[0][2] == card("A") and g.hands[1][2] == card("Q")


def test_red_king_has_no_power():
    g = rigged(hands=[[card("5")] * 4, [card("4")] * 4], deck_top=[card("K", "H")])
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    assert g.current == 1 and g.phase == Phase.TURN_START


def test_correct_slam_sheds_a_card_and_only_one_slam_per_discard():
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                      [card("5", "H"), card("9"), card("J"), card("Q")]],
               deck_top=[card("5", "D")])
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)  # a 5 hits the pile; both players know a 5 in slot 0
    assert g.phase == Phase.SNAP
    first = g.actor
    g.step(A.slot_action(0, 0))
    assert g.hands[first][0] == -1 and cards.rank(g.discard[-1]) == 5
    assert g.phase == Phase.TURN_START  # the other player got no chance
    assert g.current == 1


def test_wrong_slam_reveals_and_penalises():
    rules = RULES.with_(snap_prompt="all")
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")], [card("4")] * 4],
               deck_top=[card("8"), card("A")], rules=rules)
    g.step(A.DRAW_DECK)
    g.step(A.slot_action(0, 0))  # swap the 8 in, the 5 goes to the pile
    while g.actor != 0:
        g.step(A.PASS)
    g.step(A.slot_action(0, 1))  # slam the 6 on a 5: wrong
    assert g.mem[1][(0, 1)] == card("6")  # shown to everyone
    assert sum(c >= 0 for c in g.hands[0]) == 5


def test_only_players_who_remember_a_match_are_asked():
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                      [card("4"), card("9"), card("J"), card("Q")]],
               deck_top=[card("5", "D")])
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    assert g.phase == Phase.SNAP and g.actor == 0
    g.step(A.PASS)
    assert g.phase == Phase.TURN_START and g.current == 1


def test_slamming_an_opponent_card_gives_them_one_of_yours():
    rules = RULES.with_(snap_others=True)
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                      [card("4"), card("9"), card("J"), card("Q")]],
               deck_top=[card("10"), card("4", "H")], rules=rules)
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)  # 10: spy on their 4
    g.step(A.slot_action(1, 0))
    g.step(A.DRAW_DECK)  # player 1 draws the 4H and discards it
    g.step(A.DISCARD)
    while g.actor != 0:
        g.step(A.PASS)
    g.step(A.slot_action(1, 0))  # slam their 4
    assert g.phase == Phase.SNAP_GIVE
    g.step(A.slot_action(0, 1))  # give them my 6
    assert g.hands[1][0] == card("6") and g.hands[0][1] == -1
    assert g.mem[0][(1, 0)] == card("6")



def _who_is_asked(rules, seat0_knows):
    """Seat 1 holds a 4 (slot 0) and does not know it; seat 0 discards a 4 -> who is asked to
    slam (in order) before the turn passes."""
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                      [card("4"), card("9"), card("J"), card("Q")]],
               deck_top=[card("4", "H")], rules=rules)
    del g.mem[1][(1, 0)]
    if seat0_knows:
        g.mem[0][(1, 0)] = card("4")
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    asked = []
    while g.phase == Phase.SNAP:
        asked.append((g.actor, A.slot_action(1, 0) in g.legal_actions()))
        g.step(A.PASS)
    return asked


def test_standard_lets_anyone_slam_any_card_but_asks_only_who_knows_a_match():
    """Since 2026-12-27 (the user's call): standard offers a slam to a player who remembers a
    matching card, theirs or an opponent's, and nobody else; classic only for their own."""
    assert RULES.snap_others and RULES.snap_prompt == "known" and not RULES.snap_owner_first
    assert _who_is_asked(RULES, seat0_knows=True) == [(0, True)]
    assert _who_is_asked(RULES, seat0_knows=False) == []
    assert _who_is_asked(load_rules("classic"), seat0_knows=True) == []
    assert load_rules("classic") == RULES.with_(snap_others=False)


def test_a_seat_asked_always_is_offered_every_slam_window():
    """Game(ask_always=...) (3.22, a human at the table): that seat is asked after every discard,
    whatever it knows; the other seats only when they remember a match."""
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                      [card("4"), card("9"), card("J"), card("Q")]],
               deck_top=[card("8", "H")])
    g.ask_always = frozenset({1})
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)   # an 8: nobody holds one
    if g.phase == Phase.PEEK_OWN:
        g.step(A.PASS)
    assert g.phase == Phase.SNAP and g.actor == 1
    g.step(A.PASS)
    assert g.phase != Phase.SNAP
    assert Game(RULES, 2, seed=0, ask_always=(1,)).ask_always == {1}

def _slam_window(owner_knows, owner_first, seed):
    """Three players; seat 1 holds a 4 (slot 0); seats 0 and 2 know it; seat 0 discards a 4.
    -> who is asked first to slam."""
    rules = RULES.with_(snap_others=True, snap_owner_first=owner_first)
    g = rigged(n=3, hands=[[card("5"), card("6"), card("2"), card("3")],
                           [card("4"), card("9"), card("J"), card("Q")],
                           [card("7"), card("8"), card("K"), card("A")]],
               deck_top=[card("4", "H")], rules=rules)
    g.rng = random.Random(seed)
    for p in (0, 2):
        g.mem[p][(1, 0)] = card("4")
    if not owner_knows:
        del g.mem[1][(1, 0)]
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    assert g.phase == Phase.SNAP
    return g.actor


def test_an_owner_who_knows_its_match_slams_first():
    """snap_owner_first: the owner goes before anyone who would slam its card; without it, or
    when the owner does not know the card, who goes first is random."""
    assert {_slam_window(True, True, s) for s in range(30)} == {1}
    assert {_slam_window(True, False, s) for s in range(30)} == {0, 1, 2}
    assert {_slam_window(False, True, s) for s in range(30)} == {0, 2}


def test_owner_first_changes_nothing_when_only_owners_may_slam():
    classic = load_rules("classic")
    a, b = Game(classic, 2, seed=4), Game(classic.with_(snap_owner_first=True), 2, seed=4)
    rng = random.Random(4)
    while not a.over:
        assert a.actor == b.actor and a.legal_actions() == b.legal_actions()
        act = rng.choice(a.legal_actions())
        a.step(act)
        b.step(act)
    assert a.scores == b.scores


def test_cambio_gives_everyone_one_last_turn():
    g = Game(RULES, 3, seed=1)
    rng = random.Random(0)
    while g.turns < 3:
        legal = [a for a in g.legal_actions() if a != A.CALL_CAMBIO]
        g.step(rng.choice(legal))
    assert g.phase == Phase.TURN_START and A.CALL_CAMBIO in g.legal_actions()
    caller = g.current
    g.step(A.CALL_CAMBIO)
    others = set()
    while not g.over:
        if g.phase == Phase.TURN_START:
            assert A.CALL_CAMBIO not in g.legal_actions() and g.current != caller
            others.add(g.current)
        g.step(rng.choice(g.legal_actions()))
    assert others == {0, 1, 2} - {caller}


def test_tie_rules():
    g = rigged(hands=[[card("A")] * 1, [card("A", "H")] * 1])
    g.caller = 0
    g._end()
    assert g.shares == [0.5, 0.5]
    g = rigged(hands=[[card("A")] * 1, [card("A", "H")] * 1], rules=RULES.with_(tie="caller_loses"))
    g.caller = 0
    g._end()
    assert g.shares == [0.0, 1.0]


def test_memory_cap_asks_what_to_forget():
    g = rigged(hands=[[card("5"), card("6"), card("2"), card("3")], [card("4")] * 4],
               deck_top=[card("7")], memory=[2, None])
    g.step(A.DRAW_DECK)
    g.step(A.DISCARD)
    g.step(A.slot_action(0, 3))  # peek a third card with room for two
    assert g.phase == Phase.FORGET and g.actor == 0
    assert set(g.legal_actions()) == {A.slot_action(0, s) for s in (0, 1, 3)}
    assert g.view(0).pending == ((0, 3), card("3"))
    g.step(A.slot_action(0, 0))  # forget the 5, keep the new 3
    assert g.mem[0] == {(0, 1): card("6"), (0, 3): card("3")}
    assert g.phase == Phase.TURN_START and g.current == 1


def test_relative_seats():
    g = Game(RULES, 4, seed=0)
    v = g.view(2)
    assert v.memory == {(0, 0): g.hands[2][0], (0, 1): g.hands[2][1]}
    assert g.rel(1, 2) == 3 and g.rel(3, 2) == 1
