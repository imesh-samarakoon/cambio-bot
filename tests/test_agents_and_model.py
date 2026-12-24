"""Encoder, network, agents and arena; a tiny training run end to end (slow)."""

import json
import random

import numpy as np
import pytest
import torch

from cambio.agents.base import RandomAgent
from cambio.agents.heuristic import HeuristicAgent
from cambio.agents.neural import NeuralAgent
from cambio.env.encode import GLOBAL_DIM, N_TOKENS, SLOT_DIM, encode_batch
from cambio.eval.arena import evaluate
from cambio.game import Game, load_rules
from cambio.game import actions as A
from cambio.nn.model import CambioNet, NetConfig, load, save

RULES = load_rules()


def _midgame(seed=0, n=4, memory=None):
    g = Game(RULES, n, seed=seed, memory=memory)
    rng = random.Random(seed)
    for _ in range(25):
        legal = [a for a in g.legal_actions() if a != A.CALL_CAMBIO]
        g.step(rng.choice(legal or g.legal_actions()))
    return g


def test_encoding_sees_only_what_the_player_knows():
    for seed in range(20):
        g = _midgame(seed)
        p = g.actor
        before = encode_batch([g.view(p)], RULES.values)
        # shuffle every card p does not know among the unknown positions and the deck
        unknown = [(o, s) for o in range(g.n) for s, c in enumerate(g.hands[o])
                   if c >= 0 and (o, s) not in g.mem[p]]
        pool = [g.hands[o][s] for o, s in unknown] + g.deck
        known_cards = set(g.mem[p].values())
        if any(c in known_cards for c in pool):
            continue
        random.Random(seed).shuffle(pool)
        for (o, s), c in zip(unknown, pool, strict=False):
            g.hands[o][s] = c
        g.deck = pool[len(unknown):]
        after = encode_batch([g.view(p)], RULES.values)
        for x, y in zip(before, after, strict=True):
            np.testing.assert_array_equal(x, y)


def test_king_decision_marks_both_cards_looked_at():
    from cambio.env.encode import S_LOOK, S_SEL
    from cambio.game.engine import Phase

    for seed in range(200):
        g = Game(RULES, 3, seed=seed)
        rng = random.Random(seed)
        while not g.over and g.phase != Phase.KING_DECIDE:
            legal = g.legal_actions()
            if g.phase == Phase.HOLD and A.DISCARD in legal:
                g.step(A.DISCARD)  # discard often, so kings get used
            elif g.phase in (Phase.KING_OWN, Phase.KING_OTHER):
                g.step(max(legal))  # look, never pass
            else:
                g.step(rng.choice([a for a in legal if a != A.CALL_CAMBIO] or legal))
        if g.over:
            continue
        v = g.view(g.actor)
        slots, *_ = encode_batch([v], RULES.values)
        sel = v.selected[0] * A.MAX_SLOTS + v.selected[1]
        look = v.looked[0] * A.MAX_SLOTS + v.looked[1]
        assert v.looked[0] != 0 and slots[0, sel, S_SEL] == 1 and slots[0, look, S_LOOK] == 1
        assert slots[0, :, S_LOOK].sum() == 1
        assert v.selected in v.memory and v.looked in v.memory  # both values are known
        assert set(v.legal) == {A.PASS, A.CONFIRM}  # and it may decline
        return
    raise AssertionError("no game reached a king's decision")


def test_shapes_and_legal_mask():
    views = [_midgame(s, n=2 + s % 5).view(_midgame(s, n=2 + s % 5).actor) for s in range(6)]
    slots, glob, mask, n = encode_batch(views, RULES.values)
    assert slots.shape == (6, N_TOKENS, SLOT_DIM) and glob.shape == (6, GLOBAL_DIM)
    for v, row in zip(views, mask, strict=True):
        assert set(np.flatnonzero(row)) == set(v.legal)


def test_network_only_picks_legal_actions_and_values_sum_to_one():
    net = CambioNet(NetConfig(d_model=32, layers=1, heads=2))
    views = [_midgame(s, n=2 + s % 5).view(_midgame(s, n=2 + s % 5).actor) for s in range(10)]
    t = [torch.from_numpy(x) for x in encode_batch(views, RULES.values)]
    logits, vlogits = net(*t)
    probs = torch.softmax(logits, -1)
    assert torch.all(probs[~t[2]] < 1e-6)
    v = torch.softmax(vlogits, -1)
    assert torch.allclose(v.sum(-1), torch.ones(10))
    for row, n in zip(v, t[3], strict=True):
        assert torch.all(row[n:] < 1e-6)


def test_checkpoint_round_trip(tmp_path):
    net = CambioNet(NetConfig(d_model=32, layers=1, heads=2))
    save(net, tmp_path / "m.pt", iteration=3)
    net2, ckpt = load(tmp_path / "m.pt")
    assert ckpt["iteration"] == 3
    for a, b in zip(net.state_dict().values(), net2.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_neural_agent_plays_full_games_with_memory_caps():
    net = CambioNet(NetConfig(d_model=32, layers=1, heads=2))
    agent = NeuralAgent(net, RULES.values, record=True)
    res = evaluate(agent, RandomAgent(0), RULES, sizes=(2, 6), games_per_size=6, memory=2)
    assert set(res.by_n) == {2, 6}
    assert agent.buffer


def test_heuristic_beats_random_at_every_size():
    res = evaluate(HeuristicAgent(RULES), RandomAgent(0), RULES, games_per_size=60)
    for r in res.by_n.values():
        assert r.relative > 1.5


@pytest.mark.slow
def test_training_runs_end_to_end(tmp_path):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=2, workers=1,
                      games_per_iter=8, eval_games=4)
    train(cfg)
    assert (tmp_path / "smoke" / "latest.pt").exists()
    assert (tmp_path / "smoke" / "metrics.jsonl").read_text().count("\n") == 2
    # every start is stamped, and so is every checkpoint; a resume adds a second stamp
    _, ckpt = load(tmp_path / "smoke" / "latest.pt")
    assert ckpt["stamp"]["config"]["name"] == "smoke" and ckpt["stamp"]["rules_hash"]
    train(cfg, resume=str(tmp_path / "smoke" / "latest.pt"))
    stamps = json.loads((tmp_path / "smoke" / "run.json").read_text())["stamps"]
    assert [s["start_iteration"] for s in stamps] == [0, 2]
