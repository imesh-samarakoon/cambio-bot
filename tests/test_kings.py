"""King-decision diagnostic and the king pointer head (ROADMAP 3.8)."""

import copy
import random

import numpy as np
import torch

from cambio.agents.neural import NeuralAgent
from cambio.env.encode import S_LOOK, S_OCC, S_SEL, encode_batch
from cambio.env.runner import play
from cambio.eval.kings import KingRecorder, collect, probe, report
from cambio.game import Game, load_rules
from cambio.game import actions as A
from cambio.game.engine import Phase
from cambio.nn.model import CambioNet, NetConfig, load, save

RULES = load_rules("standard")


def _agent(king_pointer=False, record=False, seed=1, **flags):
    """A random network that never passes (PASS = 4), so it plays its kings to the decision."""
    torch.manual_seed(seed)
    net = CambioNet(NetConfig(d_model=16, layers=2, heads=2, king_pointer=king_pointer, **flags))
    with torch.no_grad():
        net.fixed_head.bias[A.PASS] = -20.0
    return NeuralAgent(net, RULES.values, seed=seed, record=record)


def _at_king_decisions(count=40):
    """Games played at random until a king's swap is to be decided (and legal)."""
    out, seed = [], 0
    while len(out) < count:
        g, rng = Game(RULES, 2 + seed % 5, seed=seed), random.Random(seed)
        seed += 1
        while not g.over:
            if g.phase == Phase.KING_DECIDE and A.CONFIRM in g.legal_actions():
                out.append(g)
                break
            g.step(rng.choice(g.legal_actions()))
    return out


def _record(policy=None):
    games = _at_king_decisions()
    rec = KingRecorder(_agent(), RULES, policy)
    rec.bind(games)
    views = [g.view(g.actor) for g in games]
    acts = rec.act_batch(views, [(i, g.actor) for i, g in enumerate(games)])
    return games, rec.rec, acts


def test_the_recorder_reads_each_king_decision_from_the_true_cards():
    games, rec, acts = _record()
    a = rec.arrays()
    assert len(rec) == len(games)
    for g, own, looked in zip(games, a["own"], a["looked"], strict=True):
        assert own == RULES.value(g.hands[g.sel[0]][g.sel[1]])
        assert looked == RULES.value(g.hands[g.sel2[0]][g.sel2[1]])
        assert g.phase == Phase.KING_DECIDE                # the real games are untouched
    assert a["layers"].shape == (len(rec), 3, 16)          # input + 2 layers
    assert a["tokens"].shape == (len(rec), 2, 16)
    assert ((a["p_swap"] >= 0) & (a["p_swap"] <= 1)).all()
    assert list(a["swapped"]) == [x == A.CONFIRM for x in acts]
    r = report(rec)
    assert r["decisions"] == len(rec)
    assert sum(b["decisions"] for b in r["behaviour"].values()) == len(rec)


def test_the_value_head_is_read_after_each_option_from_the_deciders_view():
    games, rec, _ = _record()
    net = _agent().model
    for i, g in enumerate(games):
        for a, got in ((A.CONFIRM, rec.v_swap[i]), (A.PASS, rec.v_keep[i])):
            s = copy.deepcopy(g)
            s.step(a)
            if s.over:                                     # the game's result, not the head
                assert got == s.shares[g.actor]
                continue
            t = encode_batch([s.view(g.actor)], RULES.values)
            with torch.no_grad():
                v = torch.softmax(net(*(torch.from_numpy(x) for x in t))[1], -1)[0, 0].item()
            assert abs(got - v) < 1e-5


def test_an_override_plays_the_rule_it_names():
    for policy, rule in (("lower", lambda o, lk, vs, vk: lk < o),
                         ("value", lambda o, lk, vs, vk: vs > vk)):
        _, rec, acts = _record(policy)
        a = rec.arrays()
        want = [rule(*x) for x in zip(a["own"], a["looked"], a["v_swap"], a["v_keep"],
                                      strict=True)]
        assert [x == A.CONFIRM for x in acts] == want == list(a["swapped"])
        assert any(want) and not all(want)


def test_collect_plays_the_arenas_tables():
    rec, rel = collect(_agent(), _agent(seed=2), RULES, sizes=(2, 4), games_per_size=20)
    assert set(rel) == {2, 4} and all(v >= 0 for v in rel.values())


def test_the_diagnostic_runs_on_a_net_that_reads_the_move_history():
    games = _at_king_decisions(10)
    rec = KingRecorder(_agent(history=True, belief=True), RULES)
    assert rec.history                                     # the runner gives it history views
    rec.bind(games)
    rec.act_batch([g.view(g.actor, True) for g in games],
                  [(i, g.actor) for i, g in enumerate(games)])
    assert len(rec.rec) == len(games)
    agent = _agent(history=True)
    _, rel = collect(agent, _agent(seed=2), RULES, sizes=(2,), games_per_size=6)
    assert set(rel) == {2}


def test_the_recorder_does_not_change_the_game():
    games = [Game(RULES, 3, seed=s) for s in range(200)]  # a random net seldom reaches a king
    twins = [Game(RULES, 3, seed=s) for s in range(200)]
    rec, b, c = KingRecorder(_agent(), RULES), _agent(seed=2), _agent(seed=3)
    play(games, [[rec, b, c] for _ in games])
    a, b, c = _agent(), _agent(seed=2), _agent(seed=3)
    play(twins, [[a, b, c] for _ in twins])
    assert len(rec.rec) > 0
    assert [g.scores for g in games] == [g.scores for g in twins]


def test_a_probe_finds_a_linear_signal_and_not_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 8))
    y = (x[:, 0] - x[:, 3] > 0).astype(float)
    assert probe(x, y) > 0.95
    assert probe(rng.normal(size=(600, 8)), y) < 0.6
    assert probe(x, x[:, 0] * 2 + 1, regress=True) > 0.99


def _batch():
    agent = _agent(record=True, seed=5)
    games = [Game(RULES, 2 + i % 5, seed=i) for i in range(60)]
    play(games, [[agent] * g.n for g in games])
    return [torch.from_numpy(np.concatenate([b[k] for b in agent.buffer]))
            for k in ("slots", "glob", "mask", "n")]


def test_the_king_head_moves_only_confirm_and_only_at_the_kings_decision():
    batch = _batch()
    torch.manual_seed(0)
    net = CambioNet(NetConfig(d_model=16, layers=2, heads=2, king_pointer=True))
    with torch.no_grad():
        base, _ = net(*batch)
        net.king_head.weight.normal_()
        moved, _ = net(*batch)
    diff = (moved - base).abs() > 1e-6
    deciding = (batch[0][..., S_LOOK] > 0).any(1)
    assert deciding.sum() > 5 and (~deciding).any()
    assert not diff[~deciding].any()                       # elsewhere: identical
    assert diff[deciding & batch[2][:, A.CONFIRM], A.CONFIRM].all()  # there CONFIRM moves
    others = torch.ones(diff.shape[1], dtype=torch.bool)
    others[A.CONFIRM] = False
    assert not diff[deciding][:, others].any()             # and nothing else


def test_packing_is_still_the_same_function_as_masking_with_the_king_head():
    batch = _batch()
    torch.manual_seed(0)
    net = CambioNet(NetConfig(d_model=16, layers=2, heads=2, king_pointer=True))
    with torch.no_grad():
        net.king_head.weight.normal_()
        out = []
        for pack in (True, False):
            net.pack = pack
            logits, v = net(*batch)
            out.append((logits.masked_fill(~batch[2], 0), v.softmax(-1)))
    for a, b in zip(*out, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    assert (batch[0][..., [S_SEL, S_LOOK]].amax(-1) <= batch[0][..., S_OCC]).all()


def test_a_checkpoint_from_before_the_king_head_loads_without_it(tmp_path):
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    cfg = net.config_dict()
    cfg.pop("king_pointer")
    torch.save({"config": cfg, "state": net.state_dict()}, tmp_path / "old.pt")
    old, _ = load(tmp_path / "old.pt")
    assert not old.cfg.king_pointer and not hasattr(old, "king_head")
    new = CambioNet(NetConfig(d_model=16, layers=1, heads=2, king_pointer=True))
    save(new, tmp_path / "new.pt")
    assert load(tmp_path / "new.pt")[0].cfg.king_pointer
