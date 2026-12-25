"""Public move history (ROADMAP 3.11): the engine notes each seat's turns, slams and how each slot
got its card; the encoding carries it only for a net built with history."""

import random

import numpy as np
import torch

from cambio.agents.neural import NeuralAgent
from cambio.env.encode import H_AGE, H_HOW, HIST_DIM, SLOT_DIM, encode_batch
from cambio.env.runner import play
from cambio.game import Game, load_rules
from cambio.game import actions as A
from cambio.game.engine import _HOW, _TF, HIST_TURNS, Phase
from cambio.nn.model import CambioNet, NetConfig, load

RULES = load_rules("standard")


def _play_watching(seed, n=4, steps=400, check=None):
    g, rng = Game(RULES, n, seed=seed), random.Random(seed)
    for _ in range(steps):
        if g.over:
            break
        before = (g.phase, g.actor, g.current, g.turns, [list(h) for h in g.hands],
                  g.held_from_discard)
        a = rng.choice(g.legal_actions())
        g.step(a)
        if check:
            check(g, a, *before)
    return g


def test_a_turn_joins_its_seats_recent_turns_newest_first():
    def check(g, a, ph, actor, cur, turns, hands, hfd):
        if g.turns != turns:
            assert len(g.recent[cur]) == min(HIST_TURNS, len(g.recent[cur]))
            last = g.recent[cur][0]
            assert last[_TF["deck"]] + last[_TF["discard"]] + last[_TF["call"]] == 1
            if last[_TF["call"]]:
                assert g.caller == cur
            else:
                assert last[_TF["kept"]] + last[_TF["threw_drawn"]] == 1

    for seed in range(10):
        _play_watching(seed, check=check)


def test_a_kept_card_marks_its_slot_with_the_turn_and_how_it_came():
    seen = {"kept_deck": 0, "from_discard": 0, "power": 0}

    def check(g, a, ph, actor, cur, turns, hands, hfd):
        if ph == Phase.HOLD and a != A.DISCARD:
            o, s = g._abs(a, actor)
            how = "from_discard" if hfd else "kept_deck"
            assert g.slot_since[o][s] == turns and g.slot_how[o][s] == _HOW[how]
            turn = g._turn if g.turns == turns else g.recent[cur][0]   # the turn may have ended
            assert turn[_TF["thrown_value"]] == RULES.value(hands[o][s]) / 10
            seen[how] += 1
        if ph == Phase.KING_DECIDE and a == A.CONFIRM:
            for o, s in (g.sel, g.sel2) if g.sel else ():
                assert g.slot_how[o][s] == _HOW["power"]
            seen["power"] += 1
        for o in range(g.n):        # a slot no step touched keeps its mark
            for s, c in enumerate(g.hands[o]):
                if c >= 0 and c == hands[o][s]:
                    assert g.slot_since[o][s] <= turns

    for seed in range(30):
        _play_watching(seed, check=check)
    assert seen["kept_deck"] and seen["power"]   # standard rules: no draws from the discard


def test_slams_and_misses_are_noted_by_turn():
    hits = misses = 0
    for seed in range(40):
        g = _play_watching(seed, n=3)
        hits += sum(t >= 0 for t in g.last_slam)
        misses += sum(t >= 0 for t in g.last_miss)
    assert hits and misses


def test_a_view_rotates_the_history_to_relative_seats():
    g = _play_watching(3, n=5, steps=150)
    for p in range(5):
        assert g.view(p).slot_since == ()                 # only on request
        v = g.view(p, history=True)
        for rs in range(5):
            o = (p + rs) % 5
            assert v.recent[rs] == tuple(g.recent[o])
            assert v.slot_since[rs] == tuple(g.slot_since[o])
            assert v.last_slam[rs] == g.last_slam[o]


def test_the_history_columns_only_extend_the_encoding():
    g = _play_watching(5, n=4, steps=120)
    v = g.view(g.actor, history=True)
    plain = encode_batch([v], RULES.values)
    hist = encode_batch([v], RULES.values, history=True)
    assert hist[0].shape[-1] == SLOT_DIM + HIST_DIM
    np.testing.assert_array_equal(hist[0][..., :SLOT_DIM], plain[0])
    for x, y in zip(plain[1:], hist[1:], strict=True):
        np.testing.assert_array_equal(x, y)
    h = hist[0][0, :, SLOT_DIM:]
    occ = plain[0][0, :, 0] > 0
    assert (h[occ, H_HOW:].sum(-1) == 1).all() and (h[~occ] == 0).all()
    assert ((h[:, H_AGE] >= 0) & (h[:, H_AGE] <= 1)).all()


def test_encoding_history_from_a_view_without_it_is_an_error():
    import pytest

    with pytest.raises(ValueError, match="history=True"):
        encode_batch([Game(RULES, 3, seed=0).view(0)], RULES.values, history=True)


def test_a_history_net_plays_and_an_old_checkpoint_loads_without_it(tmp_path):
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2, history=True))
    agent = NeuralAgent(net, RULES.values, seed=0)
    games = [Game(RULES, n, seed=n) for n in (2, 4, 6)]
    play(games, [[agent] * g.n for g in games])
    assert all(g.over for g in games)
    old = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    cfg = old.config_dict()
    cfg.pop("history")
    torch.save({"config": cfg, "state": old.state_dict()}, tmp_path / "old.pt")
    assert not load(tmp_path / "old.pt")[0].cfg.history
