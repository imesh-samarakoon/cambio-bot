"""The careful heuristic: legal everywhere, counts cards, and plays the moves it is built on."""

import pytest
from test_engine import card, rigged

from cambio.agents.base import RandomAgent
from cambio.agents.careful import CarefulAgent
from cambio.agents.heuristic import HeuristicAgent
from cambio.env.runner import play
from cambio.eval.arena import evaluate
from cambio.game import Game, Phase, load_rules
from cambio.game import actions as A

RULES = load_rules()


@pytest.mark.parametrize("variant", [{}, {"allow_draw_discard": True, "snap_others": True,
                                         "lock_caller": True, "powers_optional": False}])
def test_plays_only_legal_actions_under_variants_and_caps(variant):
    rules = RULES.with_(**variant)
    agent = CarefulAgent(rules)
    for seed in range(40):
        n = 2 + seed % 5
        g = Game(rules, n, seed=seed, memory=[None, 2, 5][seed % 3])
        while not g.over:
            a = agent.act(g.view(g.actor))
            assert a in g.legal_actions()
            g.step(a)


def test_card_counting_expected_value():
    g = rigged(hands=[[card("A"), card("2"), card("Q"), card("3")],
                      [card("4"), card("9"), card("A", "D"), card("Q", "D")]],
               discard_top=card("K", "H"))
    v = g.view(0)
    agent = CarefulAgent(RULES)
    # the full deck sums to 318 over 54 cards; seen: A, 2 (own peek) and the red king (-1)
    assert agent._ev(v) == pytest.approx((318 - 1 - 2 + 1) / 51)
    blind = CarefulAgent(RULES, discard_counts=False)
    assert blind._ev(v) == pytest.approx((318 - 1 - 2 + 1) / 51)  # the top card is public


def test_swaps_a_drawn_card_into_an_unknown_slot_to_learn_it():
    g = rigged(hands=[[card("A"), card("2"), card("Q"), card("3")],
                      [card("4"), card("9"), card("A", "D"), card("Q", "D")]],
               deck_top=[card("6")])
    g.step(A.DRAW_DECK)
    assert CarefulAgent(RULES).act(g.view(0)) in (A.slot_action(0, 2), A.slot_action(0, 3))
    assert CarefulAgent(RULES, know_bonus=0).act(g.view(0)) == A.DISCARD


def test_discards_a_drawn_card_to_slam_its_remembered_twin():
    g = rigged(hands=[[card("9"), card("2"), card("Q"), card("3")],
                      [card("4"), card("8"), card("A", "D"), card("Q", "D")]],
               deck_top=[card("9", "D")])
    g.step(A.DRAW_DECK)
    agent = CarefulAgent(RULES)
    assert agent.act(g.view(0)) == A.DISCARD
    g.step(A.DISCARD)
    assert g.phase == Phase.PEEK_OTHER  # a 9's power, then the slam window
    g.step(agent.act(g.view(0)))
    while g.phase == Phase.SNAP and g.actor != 0:
        g.step(A.PASS)
    assert g.phase == Phase.SNAP and g.actor == 0
    assert agent.act(g.view(0)) == A.slot_action(0, 0)


def test_king_swaps_only_for_a_lower_card():
    g = rigged(hands=[[card("5"), card("6"), card("Q"), card("3")],
                      [card("4"), card("9"), card("A"), card("Q", "D")]],
               deck_top=[card("K", "S")])
    agent = CarefulAgent(RULES)
    g.step(A.DRAW_DECK)
    assert agent.act(g.view(0)) == A.DISCARD  # a king's look is worth more than keeping a 10
    g.step(A.DISCARD)
    g.step(A.slot_action(0, 2))  # look at our Q
    g.step(A.slot_action(1, 2))  # and their A
    assert agent.act(g.view(0)) == A.CONFIRM
    g2 = rigged(hands=[[card("5"), card("6"), card("2"), card("3")],
                       [card("4"), card("9"), card("J"), card("Q", "D")]],
                deck_top=[card("K", "S")])
    g2.step(A.DRAW_DECK)
    g2.step(A.DISCARD)
    g2.step(A.slot_action(0, 2))
    g2.step(A.slot_action(1, 2))
    assert agent.act(g2.view(0)) == A.PASS


def test_beats_the_heuristic_and_random():
    for opp, floor in ((HeuristicAgent(RULES), 1.5), (RandomAgent(0), 2.5)):
        res = evaluate(CarefulAgent(RULES), opp, RULES, sizes=(2, 4), games_per_size=200)
        assert res.mean_relative > floor, res.table()


def test_batched_play_matches_one_at_a_time():
    agent = CarefulAgent(RULES)
    games = [Game(RULES, 3, seed=s) for s in range(10)]
    play(games, [[agent, HeuristicAgent(RULES), agent] for _ in games])
    for s, g in enumerate(games):
        h = Game(RULES, 3, seed=s)
        seats = [agent, HeuristicAgent(RULES), agent]
        while not h.over:
            h.step(seats[h.actor].act(h.view(h.actor)))
        assert h.scores == g.scores
