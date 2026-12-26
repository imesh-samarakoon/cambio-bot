"""Duplicate deals (ROADMAP 3.15): every deal with the candidate in every seat."""

import pytest

from cambio.agents.specs import make_agent
from cambio.eval.arena import evaluate
from cambio.eval.duplicate import DuplicateSize, duplicate
from cambio.game import Game, load_rules

RULES = load_rules("standard")


def test_a_rotation_changes_only_who_sits_where():
    a, b = Game(RULES, 2, seed=10_002), Game(RULES, 2, seed=10_002)
    assert a.hands == b.hands and a.deck == b.deck and a.current == b.current == 0


def test_the_same_deterministic_player_in_every_seat_is_all_deal():
    """careful against careful: a rotation replays the very same game, so the deal decides all."""
    r = duplicate(make_agent("careful", RULES), make_agent("careful", RULES), RULES,
                  sizes=(2, 3), deals=40).by_n
    for n in (2, 3):
        assert r[n].same_seat == 1.0 and r[n].relative == pytest.approx(1.0)
        assert r[n].stderr == pytest.approx(0.0)


def test_a_much_stronger_player_wins_whatever_it_holds():
    r = duplicate(make_agent("careful", RULES), make_agent("random", RULES), RULES,
                  sizes=(2,), deals=150).by_n[2]
    assert r.relative > 1.6 and r.swept > 0.6 and r.same_seat < 0.4
    assert r.deal_kappa < 0.5


def test_it_measures_what_the_plain_eval_measures_more_sharply():
    cand, opp = make_agent("careful", RULES), make_agent("heuristic", RULES)
    dup = duplicate(cand, opp, RULES, sizes=(2,), deals=300).by_n[2]
    plain = evaluate(cand, opp, RULES, sizes=(2,), games_per_size=600).by_n[2]
    assert abs(dup.relative - plain.relative) < 3 * plain.stderr
    assert dup.stderr <= dup.stderr_plain


def test_kappa_and_games_saved():
    r = DuplicateSize(n=2, deals=10, share=0.5, stderr=0.05, stderr_plain=0.1, same_seat=0.75,
                      expected_same_seat=0.5, swept=0.1, shut_out=0.15)
    assert r.deal_kappa == pytest.approx(0.5) and r.games_saved == pytest.approx(4.0)
    assert r.games == 20 and r.relative == pytest.approx(1.0)
