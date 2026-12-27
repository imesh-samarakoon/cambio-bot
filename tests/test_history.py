"""Public move history (ROADMAP 3.11): the engine notes each seat's turns, slams and how each slot
got its card; the encoding carries it only for a net built with history."""

import random

import numpy as np
import torch

from cambio.agents.neural import NeuralAgent
from cambio.env.encode import (
    H_AGE,
    H_HOW,
    H_SEEN,
    HIST_DIM,
    SLOT_DIM,
    HistLayout,
    encode_batch,
    hist_dim,
    hist_turns,
)
from cambio.env.runner import play
from cambio.game import Game, load_rules
from cambio.game import actions as A
from cambio.game.engine import _HOW, _TF, MAX_HIST_TURNS, Phase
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
            assert len(g.recent[cur]) == min(MAX_HIST_TURNS, len(g.recent[cur]))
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

    for seed in range(300):   # random play calls early: a king swap is rare (~1 in 40 games)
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
    assert (h[occ, H_HOW:H_SEEN].sum(-1) == 1).all() and (h[~occ] == 0).all()
    for rs in range(4):                                    # who has seen each card
        for s, flags in enumerate(v.slot_seen[rs]):
            if v.occupied[rs][s]:
                row = h[rs * A.MAX_SLOTS + s, H_SEEN:]
                assert list(row[:4]) == [float(f) for f in flags] and not row[4:].any()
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


def test_with_perfect_memory_seen_by_is_exactly_who_remembers_each_card():
    def check(g, *_):
        for o in range(g.n):
            for s, c in enumerate(g.hands[o]):
                for q in range(g.n):
                    seen = bool(g.seen[o][s] >> q & 1)
                    assert seen == ((o, s) in g.mem[q]) if c >= 0 else not g.seen[o][s]

    for seed in range(25):
        _play_watching(seed, n=2 + seed % 5, check=check)


def test_with_a_memory_cap_seen_by_keeps_what_memory_forgets():
    forgot = 0
    for seed in range(25):
        g, rng = Game(RULES, 4, seed=seed, memory=2), random.Random(seed)
        while not g.over:
            g.step(rng.choice(g.legal_actions()))
            for o in range(g.n):
                for s, c in enumerate(g.hands[o]):
                    for q in range(g.n):
                        if (o, s) in g.mem[q] and c >= 0:
                            assert g.seen[o][s] >> q & 1        # remembered implies seen
                        elif c >= 0 and g.seen[o][s] >> q & 1:
                            forgot += 1
    assert forgot


def test_the_view_gives_seen_by_in_relative_seats():
    g = _play_watching(8, n=5, steps=150)
    for p in range(5):
        v = g.view(p, history=True)
        for rs in range(5):
            for s, flags in enumerate(v.slot_seen[rs]):
                o = (p + rs) % 5
                assert flags == tuple(bool(g.seen[o][s] >> ((p + r) % 5) & 1) for r in range(5))
        # p's own flags on its own cards are what it has seen there: its memory
        mine = {(0, s) for s, f in enumerate(v.slot_seen[0]) if f[0] and v.occupied[0][s]}
        assert mine == {k for k in v.memory if k[0] == 0}


def test_a_net_reads_as_many_turns_as_its_config_says():
    """history: 6 reads each seat's last 6 turns; true is the original 3, so older checkpoints
    keep their layout. The columns after the turns are the same, shifted along."""
    assert hist_turns(True) == 3 and hist_turns(False) == 0 and hist_turns(6) == 6
    assert hist_dim(True) == HIST_DIM and hist_dim(0) == 0
    g = _play_watching(7, n=2, steps=200)
    v = g.view(g.actor, history=True)
    assert max(len(r) for r in v.recent) > 3             # the game keeps more than 3
    three = encode_batch([v], RULES.values, history=True)[0][0, :, SLOT_DIM:]
    six = encode_batch([v], RULES.values, history=6)[0][0, :, SLOT_DIM:]
    a, b = HistLayout(3), HistLayout(6)
    assert six.shape[-1] == hist_dim(6) == b.dim
    np.testing.assert_array_equal(six[:, : a.slam], three[:, : a.slam])     # turns 1-3
    np.testing.assert_array_equal(six[:, b.slam:], three[:, a.slam:])       # the rest, shifted
    rs = 0 if len(v.recent[0]) > 3 else 1
    assert six[rs * A.MAX_SLOTS + v.occupied[rs].index(True), a.slam: b.slam].any()  # turn 4+
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2, history=6))
    agent = NeuralAgent(net, RULES.values, seed=0)
    games = [Game(RULES, 2, seed=s) for s in range(3)]
    play(games, [[agent] * 2 for _ in games])
    assert all(g.over for g in games)


def test_more_turns_than_the_game_keeps_is_refused():
    import pytest

    with pytest.raises(ValueError, match="turns"):
        CambioNet(NetConfig(d_model=16, layers=1, heads=2, history=MAX_HIST_TURNS + 1))
