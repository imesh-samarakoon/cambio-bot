"""Reward variants (ROADMAP 3.5): every kind pays shares of 1, parity 1/n, and orders seats by
their hands; training runs with each."""

import json

import pytest

from cambio.train.rollout import outcome


class Done:
    def __init__(self, scores):
        self.scores = scores
        self.n = len(scores)
        best = min(scores)
        w = [p for p in range(self.n) if scores[p] == best]
        self.shares = [1 / len(w) if p in w else 0.0 for p in range(self.n)]


@pytest.mark.parametrize("kind", ["win", "rank", "margin"])
def test_every_kind_pays_shares_of_one_and_is_level_when_hands_are(kind):
    for scores in ([3, 10, 7], [0, 1], [5, 5, 5, 5], [12, 2, 2, 9, 30, -1]):
        got = outcome(Done(scores), kind)
        assert sum(got) == pytest.approx(1.0)
        order = sorted(range(len(scores)), key=scores.__getitem__)
        assert all(got[a] >= got[b] - 1e-12 for a, b in zip(order, order[1:], strict=False))
    assert outcome(Done([5, 5, 5, 5]), kind) == pytest.approx([0.25] * 4)


def test_rank_is_the_borda_share_and_margin_follows_the_gap():
    assert outcome(Done([3, 10, 7]), "rank") == pytest.approx([2 / 3, 0.0, 1 / 3])
    assert outcome(Done([1, 1, 9]), "rank") == pytest.approx([0.5, 0.5, 0.0])
    near, far = outcome(Done([4, 5]), "margin"), outcome(Done([4, 25]), "margin")
    assert 0.5 < near[0] < far[0] < 1.0      # the same win pays more by a wider margin
    assert outcome(Done([4, 5]), "win") == outcome(Done([4, 25]), "win") == [1.0, 0.0]
    with pytest.raises(ValueError):
        outcome(Done([1, 2]), "points")


def test_config_refuses_an_unknown_reward():
    from cambio.train.config import load_config

    with pytest.raises(ValueError):
        load_config("configs/train/smoke.yml", reward="points")


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["rank", "margin"])
def test_training_runs_with_each_reward(tmp_path, kind):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=2, workers=1,
                      games_per_iter=8, eval_games=4, reward=kind)
    train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    assert len(recs) == 2 and all(r["v_loss"] > 0 for r in recs)


# --- shaped rewards (ROADMAP 3.21a) ------------------------------------------------------------

def _played(n_games=8, belief=False, targets=True):
    import torch

    from cambio.agents.neural import NeuralAgent
    from cambio.env.runner import play
    from cambio.game import Game, load_rules
    from cambio.nn.model import CambioNet, NetConfig

    rules = load_rules("standard")
    torch.manual_seed(0)
    agent = NeuralAgent(CambioNet(NetConfig(d_model=16, layers=1, heads=2, belief=belief)),
                        rules.values, record=True, seed=0, targets=targets)
    games = [Game(rules, 2, seed=i) for i in range(n_games)]
    play(games, [[agent] * g.n for g in games])
    return games, agent.buffer


def _seat_steps(buffer):
    import numpy as np

    ctx = np.concatenate([b["ctx"] for b in buffer])
    traj = {}
    for i, (gi, seat) in enumerate(ctx):
        traj.setdefault((int(gi), int(seat)), []).append(i)
    return traj


def test_with_full_returns_shaping_only_adds_a_function_of_the_state():
    """lambda = 1: each advantage is the shaped return less the value; the potentials telescope
    to -potential(now), so shaping adds shaping x the seat's total now, whatever is played."""
    import numpy as np

    from cambio.train.rollout import _to_batch

    games, buf = _played()
    plain = _to_batch(buf, games, 1.0, "margin")
    shaped = _to_batch(buf, games, 1.0, "margin", shaping=0.05)
    np.testing.assert_allclose(shaped["adv"] - plain["adv"], 0.05 * plain["totals"][:, 0],
                               atol=1e-5)
    np.testing.assert_array_equal(shaped["shares"], plain["shares"])   # the value target


def test_with_one_step_returns_each_decision_earns_its_seats_fall_in_total():

    from cambio.train.rollout import _to_batch

    games, buf = _played()
    plain = _to_batch(buf, games, 0.0, "margin")
    shaped = _to_batch(buf, games, 0.0, "margin", shaping=0.05)
    tot = plain["totals"][:, 0]
    for idx in _seat_steps(buf).values():
        for k, i in enumerate(idx):
            after = tot[idx[k + 1]] if k + 1 < len(idx) else 0.0   # potential 0 at the end
            assert shaped["adv"][i] - plain["adv"][i] == pytest.approx(
                0.05 * (tot[i] - after), abs=1e-5)


def test_shaping_needs_the_true_totals_and_a_sane_coefficient():
    from cambio.train.config import load_config
    from cambio.train.rollout import _to_batch

    games, buf = _played(n_games=2, targets=False)
    with pytest.raises(ValueError, match="true totals"):
        _to_batch(buf, games, 0.95, shaping=0.05)
    with pytest.raises(ValueError, match="shaping"):
        load_config(None, shaping=-0.1)


def test_rollouts_record_the_totals_for_shaping_without_belief_heads():
    from cambio.nn.model import CambioNet, NetConfig
    from cambio.train import rollout
    from cambio.train.config import TrainConfig
    from cambio.train.ppo import _cpu_state

    net = NetConfig(d_model=16, layers=1, heads=2)
    base = {**TrainConfig(players=[2], net=net).as_dict(), "net": net.__dict__}
    task = {"weights": _cpu_state(CambioNet(net)), "games": 4, "seed": 2}
    plain = rollout.collect({**task, "cfg": base})
    shaped = rollout.collect({**task, "cfg": {**base, "shaping": 0.05}})
    assert "totals" in shaped and "totals" not in plain
    assert (shaped["action"] == plain["action"]).all()
    assert not (shaped["adv"] == plain["adv"]).all()


# --- weights by decision kind (ROADMAP 3.21b) --------------------------------------------------

def _kinds(rules_name, n_games=60):
    import numpy as np
    import torch

    from cambio.agents.careful import CarefulAgent
    from cambio.agents.neural import NeuralAgent
    from cambio.env.runner import play
    from cambio.game import Game, load_rules
    from cambio.nn.model import CambioNet, NetConfig

    rules = load_rules(rules_name)
    torch.manual_seed(0)
    agent = NeuralAgent(CambioNet(NetConfig(d_model=16, layers=1, heads=2)), rules.values,
                        record=True, seed=0, kinds=True)
    games = [Game(rules, 2, seed=i) for i in range(n_games)]
    play(games, [[agent, CarefulAgent(rules)] for _ in games])
    phase = np.concatenate([b["glob"] for b in agent.buffer])
    kind = np.concatenate([b["kind"] for b in agent.buffer])
    return phase, kind


def test_a_slam_window_with_a_known_match_is_a_kind_of_its_own():
    from cambio.agents.neural import N_KINDS
    from cambio.env.encode import _G
    from cambio.game.engine import N_PHASES, Phase

    for rules, both in (("standard", False), ("slam-open", True)):
        glob, kind = _kinds(rules)
        phase = glob[:, _G["phase"]:_G["phase"] + N_PHASES].argmax(1)
        snap = phase == Phase.SNAP
        assert ((kind == N_KINDS - 1) <= snap).all()                 # only in slam windows
        assert (kind[~snap] == phase[~snap]).all()                   # else the phase
        known = (kind[snap] == N_KINDS - 1).mean()
        if both:   # every window is offered: most hold no known match
            assert 0 < known < 0.5
        else:      # only a player who knows a match is offered one
            assert known == 1.0


def test_kind_weights_are_inverse_shares_to_a_power_with_mean_one_and_a_cap():
    import torch

    from cambio.train.config import TrainConfig
    from cambio.train.ppo import kind_weights

    k = torch.tensor([0, 0, 0, 1])
    w = kind_weights(k, TrainConfig(kind_weight=1.0))
    torch.testing.assert_close(w, torch.tensor([2 / 3, 2 / 3, 2 / 3, 2.0]))
    w = kind_weights(k, TrainConfig(kind_weight=0.5))
    assert w[3] / w[0] == pytest.approx(3 ** 0.5)
    assert kind_weights(k, TrainConfig(kind_weight=1.0, kind_weight_max=1.5)).max() == 1.5


def test_an_update_with_kind_weights_differs_and_rollouts_record_kinds():
    import torch

    from cambio.nn.model import CambioNet, NetConfig
    from cambio.train import rollout
    from cambio.train.config import TrainConfig
    from cambio.train.ppo import _cpu_state, ppo_update

    net = NetConfig(d_model=16, layers=1, heads=2)
    cfg = TrainConfig(players=[2], net=net, rules="slam-open", kind_weight=1.0)
    task_cfg = {**cfg.as_dict(), "net": net.__dict__}
    w = _cpu_state(CambioNet(net))
    b = rollout.collect({"cfg": task_cfg, "weights": w, "games": 8, "seed": 2})
    assert len(b["kind"]) == len(b["action"])
    after = []
    for kw in (0.0, 1.0):
        torch.manual_seed(1)
        model = CambioNet(net)
        model.load_state_dict(w)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        ppo_update(model, opt, b, TrainConfig(epochs=1, kind_weight=kw), "cpu")
        after.append(model.state_dict())
    assert any(not torch.equal(after[0][k], after[1][k]) for k in after[0])


# --- shaping by the fall in total, and its schedule (the user's variant, 2026-12-26) -----------

def test_fall_shaping_credits_the_last_decision_up_to_the_final_total():
    import numpy as np

    from cambio.train.rollout import _to_batch

    games, buf = _played()
    plain = _to_batch(buf, games, 0.0, "margin")
    shaped = _to_batch(buf, games, 0.0, "margin", shaping=0.05, shaping_kind="fall")
    tot = plain["totals"][:, 0]
    for (gi, seat), idx in _seat_steps(buf).items():
        final = games[gi].scores[seat]
        for k, i in enumerate(idx):
            after = tot[idx[k + 1]] if k + 1 < len(idx) else final
            assert shaped["adv"][i] - plain["adv"][i] == pytest.approx(
                0.05 * (tot[i] - after), abs=1e-5)
    # with full returns it adds the fall from now to the end: an objective of its own
    full = _to_batch(buf, games, 1.0, "margin", shaping=0.05, shaping_kind="fall")
    base = _to_batch(buf, games, 1.0, "margin")
    finals = np.zeros_like(tot)
    for (gi, seat), idx in _seat_steps(buf).items():
        finals[idx] = games[gi].scores[seat]
    np.testing.assert_allclose(full["adv"] - base["adv"], 0.05 * (tot - finals), atol=1e-5)


def test_shaping_stops_where_the_schedule_says():
    from cambio.train.config import TrainConfig, load_config

    cfg = TrainConfig(shaping=0.05, shaping_until=0.5)
    assert cfg.scheduled(0.0)["shaping"] == 0.05 and cfg.scheduled(0.49)["shaping"] == 0.05
    assert cfg.scheduled(0.5)["shaping"] == 0.0 and cfg.scheduled(1.0)["shaping"] == 0.0
    assert TrainConfig(shaping=0.05).scheduled(1.0)["shaping"] == 0.05
    with pytest.raises(ValueError, match="shaping_kind"):
        load_config(None, shaping_kind="bonus")


@pytest.mark.slow
def test_training_switches_shaping_off_halfway(tmp_path):
    from cambio.train.config import load_config
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=4, workers=1,
                      games_per_iter=8, eval_games=4, players=[2], shaping=0.05,
                      shaping_kind="fall", shaping_until=0.5)
    train(cfg)
    recs = [json.loads(x) for x in (tmp_path / "smoke" / "metrics.jsonl").read_text().splitlines()]
    assert [r["shaping"] for r in recs] == [0.05, 0.05, 0.0, 0.0]
