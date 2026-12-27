"""A privileged critic (ROADMAP 3.20): a value net of its own that also reads every true card,
used only in training as the baseline advantages are measured from; play never sees it."""

import json

import numpy as np
import pytest
import torch

from cambio.agents.neural import NeuralAgent
from cambio.env.encode import truth
from cambio.env.runner import play
from cambio.game import Game, load_rules
from cambio.game.cards import N_CLASSES
from cambio.nn.model import CambioNet, NetConfig, load
from cambio.train import rollout
from cambio.train.config import TrainConfig, load_config
from cambio.train.ppo import _cpu_state, critic_loss, ppo_update
from cambio.train.rollout import _to_batch

RULES = load_rules("standard")
NET = NetConfig(d_model=16, layers=1, heads=2)


def _critic(seed=0):
    torch.manual_seed(seed)
    return CambioNet(TrainConfig(net=NET).critic_net()).eval()


def _play(critic=None, n_games=12, belief=False):
    torch.manual_seed(0)
    net = CambioNet(NetConfig(d_model=16, layers=1, heads=2, belief=belief))
    agent = NeuralAgent(net, RULES.values, record=True, seed=0, targets=belief, critic=critic)
    games = [Game(RULES, 2, seed=i) for i in range(n_games)]
    play(games, [[agent] * g.n for g in games])
    return games, agent


def test_the_critic_net_is_the_policys_shape_with_the_true_cards_and_no_extra_heads():
    c = TrainConfig(net=NetConfig(d_model=16, layers=1, heads=2, belief=True, history=6,
                                  king_pointer=True)).critic_net()
    assert c.privileged and not c.belief and not c.king_pointer
    assert (c.d_model, c.layers, c.history) == (16, 1, 6)


def test_a_privileged_net_reads_the_true_cards():
    games, agent = _play(n_games=2)
    b = [torch.as_tensor(np.concatenate([x[k] for x in agent.buffer]))
         for k in ("slots", "glob", "mask", "n")]
    cards = torch.as_tensor(np.stack([truth(games[gi], s, RULES.values)[0]
                                      for x in agent.buffer for gi, s in x["ctx"]]))
    critic = _critic()
    with pytest.raises(ValueError, match="true_cards"):
        critic(*b)
    _, v = critic(*b, true_cards=cards)
    other = cards.clone()
    other[cards >= 0] = (cards[cards >= 0] + 3) % N_CLASSES        # other cards, same positions
    _, v2 = critic(*b, true_cards=other)
    assert not torch.allclose(v, v2)


def test_with_a_critic_the_recorded_baseline_is_the_critics_value():
    critic = _critic(seed=5)
    games, agent = _play(critic=critic)
    rec = agent.buffer[0]
    assert "cards" in rec                                   # recorded even without belief heads
    t = [torch.from_numpy(rec[k]) for k in ("slots", "glob", "mask", "n")]
    with torch.no_grad():
        _, own = agent.model(*t)
        _, cv = critic(*t, true_cards=torch.from_numpy(rec["cards"]))
    np.testing.assert_allclose(rec["value"], torch.softmax(cv, -1)[:, 0].numpy(), rtol=1e-5)
    assert not np.allclose(rec["value"], torch.softmax(own, -1)[:, 0].numpy())


def test_rollouts_take_the_critic_from_the_task():
    cfg = TrainConfig(players=[2], net=NET, critic="privileged")
    task_cfg = {**cfg.as_dict(), "net": NET.__dict__, "critic_net": cfg.critic_net().__dict__}
    w = _cpu_state(CambioNet(NET))
    base = {"cfg": task_cfg, "weights": w, "games": 4, "seed": 2}
    own = rollout.collect(base)
    priv = rollout.collect({**base, "critic": _cpu_state(_critic(seed=9))})
    np.testing.assert_array_equal(own["action"], priv["action"])     # the critic does not act
    assert not np.allclose(own["value"], priv["value"])
    assert not np.allclose(own["adv"], priv["adv"])


def test_the_update_fits_the_critic_and_leaves_play_to_the_network():
    critic = _critic()
    games, agent = _play(critic=critic, n_games=60)
    b = _to_batch(agent.buffer, games, 0.95)
    cfg = TrainConfig(epochs=1, minibatch=512, lr=3e-3, critic="privileged")
    opt = torch.optim.Adam(agent.model.parameters(), lr=cfg.lr)
    copt = torch.optim.Adam(critic.parameters(), lr=cfg.lr)
    first = ppo_update(agent.model, opt, b, cfg, "cpu", critic=critic, critic_opt=copt)
    for _ in range(10):
        last = ppo_update(agent.model, opt, b, cfg, "cpu", critic=critic, critic_opt=copt)
    assert last["critic_v_loss"] < first["critic_v_loss"]
    assert "v_loss" in last                                 # the network's own head still trains
    t = {k: torch.as_tensor(b[k]) for k in ("slots", "glob", "mask", "n", "cards", "shares")}
    assert critic_loss(critic, t, slice(None)).item() == pytest.approx(
        last["critic_v_loss"], abs=0.05)


def test_micro_batches_take_the_same_critic_step():
    games, agent = _play(critic=_critic(), n_games=20)
    b = _to_batch(agent.buffer, games, 0.95)
    cfg = TrainConfig(epochs=1, minibatch=4096, critic="privileged", decoupled=False)
    after = []
    for micro in (0, 64):
        torch.manual_seed(1)
        model, critic = CambioNet(NET), _critic(seed=3)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        copt = torch.optim.SGD(critic.parameters(), lr=0.1)
        ppo_update(model, opt, b, TrainConfig(**{**cfg.__dict__, "micro_batch": micro}), "cpu",
                   critic=critic, critic_opt=copt)
        after.append(critic.state_dict())
    for k in after[0]:
        torch.testing.assert_close(after[0][k], after[1][k], rtol=1e-4, atol=1e-6)


def test_config_checks_the_critic():
    with pytest.raises(ValueError, match="unknown critic"):
        load_config(None, critic="oracle")
    with pytest.raises(ValueError, match="fp32 or bf16"):
        load_config(None, critic="privileged", precision="fp16")
    assert load_config(None).critic == "shared"


@pytest.mark.slow
def test_training_with_a_privileged_critic_resumes_with_it_and_plays_without(tmp_path):
    from cambio.train.ppo import train

    cfg = load_config("configs/train/smoke.yml", out_dir=str(tmp_path), iterations=2, workers=1,
                      games_per_iter=8, eval_games=4, eval_every=2, players=[2],
                      critic="privileged")
    train(cfg)
    run = tmp_path / "smoke"
    recs = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert all("critic_v_loss" in r and "v_loss" in r for r in recs)
    ckpt = torch.load(run / "latest.pt", weights_only=False)
    assert "critic" in ckpt
    model, _ = load(run / "latest.pt")                  # plays as an ordinary network
    assert not model.cfg.privileged
    train(cfg, resume=str(run / "latest.pt"))
    after = torch.load(run / "latest.pt", weights_only=False)
    assert after["iteration"] == 4
    assert any(not torch.equal(ckpt["critic"][k], after["critic"][k]) for k in ckpt["critic"])
