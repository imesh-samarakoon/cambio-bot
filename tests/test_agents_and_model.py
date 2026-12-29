"""Encoder, network, agents and arena; a tiny training run end to end (slow)."""

import json
import random

import numpy as np
import pytest
import torch

from cambio.agents.base import RandomAgent
from cambio.agents.heuristic import HeuristicAgent
from cambio.agents.neural import NeuralAgent
from cambio.env.encode import (
    GLOBAL_DIM,
    N_TOKENS,
    SLOT_DIM,
    HistLayout,
    encode_batch,
    global_layout,
)
from cambio.env.runner import play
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
        before = [encode_batch([g.view(p, h)], RULES.values, history=h) for h in (False, True)]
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
        after = [encode_batch([g.view(p, h)], RULES.values, history=h) for h in (False, True)]
        for b, a in zip(before, after, strict=True):   # with and without the move history
            for x, y in zip(b, a, strict=True):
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


def _real_batch(n_games=24, seed=0):
    """Decisions from whole games of 2..6 players (late positions hold penalty cards)."""
    torch.manual_seed(seed)
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2))
    rules = load_rules("classic")  # own slams only: slams shed cards, so most positions are empty
    agent = NeuralAgent(net, rules.values, record=True, seed=seed)
    games = [Game(rules, 2 + i % 5, seed=seed + i) for i in range(n_games)]
    play(games, [[agent] * g.n for g in games])
    return [torch.from_numpy(np.concatenate([b[k] for b in agent.buffer]))
            for k in ("slots", "glob", "mask", "n")]


def test_packing_card_positions_is_the_same_function_as_masking_them():
    torch.manual_seed(0)
    net = CambioNet(NetConfig(d_model=32, layers=2, heads=4))
    batch = _real_batch()
    out, grads = [], []
    for pack in (True, False):
        net.pack = pack
        net.zero_grad()
        logits, vlogits, h = net(*batch, return_hidden=True)
        legal = batch[2]
        (logits[legal].sum() + torch.log_softmax(vlogits, -1)[:, 0].sum()).backward()
        out.append((logits.masked_fill(~legal, 0), torch.softmax(vlogits, -1), h))
        grads.append([p.grad.clone() for p in net.parameters()])
    from cambio.env.encode import S_OCC

    # hidden states agree where a card is; packing leaves zeros where none is
    card = torch.cat([torch.ones(len(batch[0]), 1, dtype=torch.bool),
                      batch[0][..., S_OCC] > 0], dim=1).unsqueeze(-1)
    out[1] = (*out[1][:2], out[1][2] * card)
    for a, b in zip(*out, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    for a, b in zip(*grads, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)  # summation order
    # and it packs: most positions hold no card
    assert card.sum(1).float().mean() < 49 / 2, card.sum(1).float().mean()


def test_a_checkpoint_from_before_skip_empty_keeps_its_behaviour(tmp_path):
    net = CambioNet(NetConfig(d_model=32, layers=1, heads=2, skip_empty=False))
    cfg = net.config_dict()
    del cfg["skip_empty"]
    torch.save({"config": cfg, "state": net.state_dict()}, tmp_path / "old.pt")
    old, _ = load(tmp_path / "old.pt")
    assert old.cfg.skip_empty is False
    batch = _real_batch(n_games=5)
    torch.testing.assert_close(old(*batch), net(*batch))
    new = CambioNet(NetConfig(d_model=32, layers=1, heads=2))
    new.load_state_dict(net.state_dict())  # same weights, empty slots now skipped: differs
    assert not torch.allclose(new(*batch)[1], net(*batch)[1])


def _narrow(net: CambioNet, seats: int) -> dict:
    """net's state as a ``seats``-seat build of the code would have saved it, after zeroing what
    the extra seats read and write in ``net`` itself (so both compute the same function)."""
    grow = A.MAX_SEATS - seats
    st = {k: v.clone() for k, v in net.state_dict().items()}
    keep = []
    for name, (_, size) in global_layout(seats).items():
        start = global_layout()[name][0]
        keep.extend(range(start, start + size))
    gone = sorted(set(range(GLOBAL_DIM)) - set(keep))
    at = SLOT_DIM + HistLayout(6, seats).dim
    with torch.no_grad():
        net.glob_in.weight[:, gone] = 0
        net.slot_in.weight[:, at: at + grow] = 0
        net.seat_emb[seats:] = 0
        for head in (net.value_head[2], net.total_head):
            head.weight[seats:] = 0
            head.bias[seats:] = 0
    st = {k: v.clone() for k, v in net.state_dict().items()}
    st["glob_in.weight"] = st["glob_in.weight"][:, keep]
    w = st["slot_in.weight"]
    st["slot_in.weight"] = torch.cat([w[:, :at], w[:, at + grow:]], 1)
    st["seat_emb"] = st["seat_emb"][:seats]
    for head in ("value_head.2", "total_head"):
        for part in ("weight", "bias"):
            st[f"{head}.{part}"] = st[f"{head}.{part}"][:seats]
    return st


def test_a_six_seat_checkpoint_loads_and_plays_as_before(tmp_path):
    """MAX_SEATS went from 6 to 8 (2026-12-29): an older checkpoint widens on load and computes
    exactly what it did at every table size it knew."""
    from cambio.stamp import observation

    torch.manual_seed(0)
    net = CambioNet(NetConfig(d_model=32, layers=1, heads=2, belief=True, history=6))
    old = _narrow(net, 6)
    assert old["seat_emb"].shape[0] == 6
    obs = {**observation(), "max_seats": 6, "global_dim": GLOBAL_DIM - 6,
           "n_actions": A.SLOT_BASE + 6 * A.MAX_SLOTS}
    torch.save({"config": net.config_dict(), "state": old, "stamp": {"observation": obs}},
               tmp_path / "six.pt")
    wide, _ = load(tmp_path / "six.pt")
    for k, v in net.state_dict().items():
        torch.testing.assert_close(wide.state_dict()[k], v)
    gs = [_midgame(seed=s, n=n) for s, n in enumerate((2, 3, 6, 6))]
    views = [g.view(g.actor, history=True) for g in gs]
    slots, glob, mask, n = (torch.from_numpy(x) for x in encode_batch(views, RULES.values,
                                                                      history=6))
    torch.testing.assert_close(wide(slots, glob, mask, n), net(slots, glob, mask, n))
    with pytest.raises(ValueError, match="observation layout"):  # other changes still refuse
        torch.save({"config": net.config_dict(), "state": old,
                    "stamp": {"observation": {**obs, "slot_dim": 1}, "commit": "abc"}},
                   tmp_path / "bad.pt")
        load(tmp_path / "bad.pt")


def test_eight_players_play_to_the_end():
    g = Game(RULES, 8, seed=3)
    agents = [HeuristicAgent(RULES) for _ in range(8)]
    play([g], [agents])
    assert g.over and len(g.scores) == 8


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


def test_an_evaluation_task_scores_one_table_size_as_evaluate_does():
    from cambio.agents.specs import make_agent
    from cambio.train.ppo import _cpu_state, eval_size

    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2)).eval()
    cfg = {"rules": "standard", "rules_overrides": {}, "net": net.config_dict(),
           "discard_counts": True, "eval_games": 6, "memory": [None]}
    got, seconds = eval_size({"cfg": cfg, "weights": _cpu_state(net), "n": 3, "seed": 5,
                              "opponent": "heuristic", "opp_seed": 1})
    want = evaluate(NeuralAgent(net, RULES.values, seed=5), make_agent("heuristic", RULES, 1),
                    RULES, sizes=(3,), games_per_size=6).by_n[3]
    assert got == want and seconds > 0


@pytest.mark.slow
@pytest.mark.parametrize("overlap", [True, False])
def test_training_runs_end_to_end(tmp_path, overlap):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=2, workers=1,
                      games_per_iter=8, eval_games=4, overlap=overlap)
    train(cfg)
    assert (tmp_path / "smoke" / "latest.pt").exists()
    recs = [json.loads(x) for x in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    assert [r["iter"] for r in recs] == [1, 2]
    assert all(r["rollout_s"] > 0 and r["wait_s"] >= 0 and r["decisions"] > 0 for r in recs)
    # eval_every 2: the last record carries the evaluation, scored in the pool
    key = "vs_" + cfg.eval_opponent.split(":")[0]
    assert f"{key}_rel_mean" in recs[1] and recs[1]["eval_s"] > 0
    assert f"{key}_rel_mean" not in recs[0]
    # every start is stamped, and so is every checkpoint; a resume adds a second stamp
    _, ckpt = load(tmp_path / "smoke" / "latest.pt")
    assert ckpt["stamp"]["config"]["name"] == "smoke" and ckpt["stamp"]["rules_hash"]
    train(cfg, resume=str(tmp_path / "smoke" / "latest.pt"))
    stamps = json.loads((tmp_path / "smoke" / "run.json").read_text())["stamps"]
    assert [s["start_iteration"] for s in stamps] == [0, 2]
