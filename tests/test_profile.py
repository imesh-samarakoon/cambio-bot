"""The training profiler: its timers leave the code as they found it, its sectioned update is the
real update, and a whole profile runs end to end (slow)."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from cambio.agents.base import Agent, RandomAgent
from cambio.cli import main
from cambio.game import Game
from cambio.nn.model import CambioNet, NetConfig
from cambio.train import profile as P
from cambio.train.config import TrainConfig
from cambio.train.ppo import ppo_update

TINY = dict(players=[2, 3], net=NetConfig(d_model=16, layers=1, heads=2), games_per_iter=8,
            workers=2, epochs=2, minibatch=64, eval_games=2, eval_every=10)


def test_timers_restore_what_they_wrap():
    step, act_batch = Game.step, Agent.act_batch
    clock = {"x": 0.0, "y": 0.0}
    with P._timed(clock, Game, "step", "x"), P._timed(clock, RandomAgent, "act_batch", "y"):
        g, a = Game(P.load_rules(), 2, seed=0), RandomAgent(0)
        while not g.over:
            g.step(a.act_batch([g.view(g.actor)], [(0, g.actor)])[0])
    assert clock["x"] > 0 and clock["y"] > 0
    assert Game.step is step
    assert "act_batch" not in vars(RandomAgent)  # inherited: not pinned on the subclass
    assert RandomAgent.act_batch is act_batch


def _batch(cfg: TrainConfig, model: CambioNet) -> dict:
    out = P.collect(P._tasks(cfg, model, P.random.Random(0))[0])
    return {k: v for k, v in out.items() if k not in ("n_games", "mean_len")}


def test_decoupled_ppo_without_lag_is_plain_ppo():
    """Games played by the weights being updated: the proximal policy is the behaviour policy,
    every importance weight is 1, and the update is plain PPO's."""
    cfg = TrainConfig(**TINY)
    torch.manual_seed(0)
    model = CambioNet(cfg.net).eval()
    batch = _batch(cfg, model)
    state = P._cpu_state(model)
    after = []
    for decoupled in (False, True):
        m = CambioNet(cfg.net)
        m.load_state_dict(state)
        m.eval()
        opt = torch.optim.SGD(m.parameters(), lr=0.01)  # Adam amplifies float noise
        torch.manual_seed(1)
        out = ppo_update(m, opt, batch, replace(cfg, decoupled=decoupled), torch.device("cpu"))
        after.append(P._cpu_state(m))
    assert abs(out["lag_kl"]) < 1e-5
    for k in after[0]:
        np.testing.assert_allclose(after[0][k], after[1][k], rtol=1e-4, atol=1e-5)


def test_sectioned_update_is_the_real_update():
    cfg = TrainConfig(**TINY)
    torch.manual_seed(0)
    model = CambioNet(cfg.net).eval()
    batch = _batch(cfg, model)
    state = P._cpu_state(model)
    after = []
    for fn in (ppo_update, P._update_sections):
        m = CambioNet(cfg.net)
        m.load_state_dict(state)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.lr)
        torch.manual_seed(1)  # the minibatch permutation
        fn(m, opt, batch, cfg, torch.device("cpu"))
        after.append(P._cpu_state(m))
    for k in after[0]:
        np.testing.assert_allclose(after[0][k], after[1][k], rtol=1e-5, atol=1e-6)


def test_worker_and_eval_profiles_account_for_their_time():
    step = Game.step
    cfg = TrainConfig(**TINY)
    model = CambioNet(cfg.net).eval()
    w = P.profile_worker(cfg, model)
    assert w["decisions"] > 0
    assert abs(sum(w["sections"].values()) - w["total_s"]) < 1e-6
    assert all(v >= 0 for v in w["sections"].values())
    e = P.profile_eval(cfg, model)
    assert e["decisions"] > 0 and abs(sum(e["sections"].values()) - e["total_s"]) < 1e-6
    assert Game.step is step
    from cambio.agents.careful import CarefulAgent

    assert "act_batch" not in vars(CarefulAgent)


@pytest.mark.slow
def test_layer_parts_are_the_layer():
    """profile_layer times the model's own layer in two halves: run in turn, they are it."""
    torch.manual_seed(0)
    model = CambioNet(NetConfig(d_model=16, layers=1, heads=2)).train()
    layer = model.trunk.layers[0]
    x = torch.randn(5, 7, 16)
    pad = torch.arange(7).unsqueeze(0) >= torch.tensor([7, 3, 1, 5, 2]).unsqueeze(1)
    both = P.feed_forward_block(layer, P.attention_block(layer, x, pad))
    whole = model.trunk(x, src_key_padding_mask=pad)
    keep = ~pad
    assert torch.allclose(both[keep], whole[keep], atol=1e-6)


def test_padding_counts_the_tokens_the_trunk_packs():
    cfg = TrainConfig(name="t", **TINY)
    torch.manual_seed(0)
    model = CambioNet(cfg.net).eval()
    batch = _batch(cfg, model)
    whole = P.padding(model, batch, minibatch=len(batch["n"]))     # one minibatch: all rows
    kept = ~model.skipped(torch.as_tensor(batch["slots"]), torch.as_tensor(batch["n"]))
    lengths = kept.sum(1) + 1
    assert whole["max_length"] == whole["mean_longest"] == int(lengths.max())
    assert whole["padding_share"] == pytest.approx(1 - lengths.float().mean().item()
                                                   / int(lengths.max()))
    small = P.padding(model, batch, minibatch=16)
    assert whole["mean_length"] == small["mean_length"]
    assert small["mean_longest"] <= whole["mean_longest"]
    assert 0 <= small["padding_share"] <= whole["padding_share"] + 1e-9


def test_layer_profile_runs():
    cfg = TrainConfig(name="t", **TINY)
    torch.manual_seed(0)
    model = CambioNet(cfg.net).eval()
    out = P.profile_layer(model, _batch(cfg, model), "cpu", minibatch=32, repeats=1)
    assert set(out["sections"]) == {"attention block", "attention core", "feed-forward block"}
    assert all(v > 0 for v in out["sections"].values())


def test_profile_command(tmp_path, capsys):
    cfg = tmp_path / "tiny.yml"
    cfg.write_text("players: [2, 3]\nnet: {d_model: 16, layers: 1, heads: 2}\n"
                   "games_per_iter: 8\nworkers: 2\nepochs: 1\nminibatch: 64\neval_games: 2\n")
    main(["profile", "--config", str(cfg), "--iterations", "1", "--devices", "cpu",
          "--minibatch", "32,64", "--json", str(tmp_path / "p.json")])
    out = capsys.readouterr().out
    assert "rollouts, 2 worker processes" in out and "minibatch     32" in out
    assert "in-training evaluation" in out and (tmp_path / "p.json").exists()
    assert "of the trunk's tokens are padding" in out and "feed-forward block" in out


def test_schedules_decay_linearly_to_their_final_value():
    cfg = TrainConfig(lr=1e-3, lr_final=1e-4, entropy=0.01)
    assert cfg.scheduled(0.0) == {"lr": 1e-3, "entropy": 0.01, "shaping": 0.0}
    assert abs(cfg.scheduled(0.5)["lr"] - 5.5e-4) < 1e-12
    assert abs(cfg.scheduled(1.0)["lr"] - 1e-4) < 1e-12
    assert cfg.scheduled(1.0)["entropy"] == 0.01  # no entropy_final: constant
    assert replace(cfg, entropy_final=0.0).scheduled(0.25)["entropy"] == 0.0075
